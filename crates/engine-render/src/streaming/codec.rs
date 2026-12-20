//! Versioned identity for cooked texture bytes and the required shader sampling contract.
//!
//! Texture encoding is separate from R6 byte transport. Native KTX2 carries a
//! Vulkan format number. A future payload codec must be explicitly recognized
//! before any of its pages can enter the native GPU upload path.

mod capabilities;
mod format;
pub use capabilities::{TextureCapabilities, optional_texture_features};
pub use format::{BlockLayout, GpuUnsupported, TextureFormat};

/// Shader interpretation of the channels returned by the GPU.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[non_exhaustive]
#[repr(u16)]
pub enum Decode {
    /// Use the GPU's channels as delivered, including hardware sRGB conversion.
    Direct = 0,
    /// Decode linear UNORM xyz to a signed tangent-space normal.
    NormalXyzUnorm = 1,
    /// Decode linear UNORM rg to signed xy and reconstruct positive z.
    NormalXyUnorm = 2,
    /// Use the first channel as a scalar.
    ScalarRed = 3,
    /// Reconstruct a U16 texel from two exact bytes (low byte R, high byte G).
    HeightU16Rg8 = 4,
}

/// Shader and sampler requirements of the decode contract.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[non_exhaustive]
#[repr(u16)]
pub enum Sampling {
    /// Hardware filtering with a filterable float sample type.
    Filtering = 0,
    /// Sampling with a non-filtering sampler.
    NonFiltering = 1,
    /// Integer texel coordinates and explicit reconstruction before filtering.
    TexelLoad = 2,
}

/// Stable texture identity for an asset manifest.
///
/// Keep these fields in cache keys: equal block sizes don't imply equal
/// payloads, and equal payload formats don't imply equal shader bindings.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct TextureEncoding {
    /// Identity schema. Unknown versions remain opaque.
    pub version: u16,
    /// Payload codec within this version.
    pub codec: u16,
    /// Codec-specific payload format. Native KTX2 uses the Vulkan format.
    pub payload: u32,
    /// Versioned shader decode identifier.
    pub decode: u16,
    /// Versioned sampling identifier.
    pub sampling: u16,
}

impl TextureEncoding {
    /// This schema ships with R7.
    pub const VERSION: u16 = 1;
    /// Native, directly uploaded KTX2 payload codec in schema 1.
    pub const NATIVE_KTX2: u16 = 1;

    /// Describe a native variant. Call [Self::validate_native] to admit it.
    pub const fn native(format: TextureFormat, decode: Decode, sampling: Sampling) -> Self {
        Self {
            version: Self::VERSION,
            codec: Self::NATIVE_KTX2,
            payload: format.vk_format(),
            decode: decode as u16,
            sampling: sampling as u16,
        }
    }

    /// Resolve a known, compatible native decoding contract.
    pub fn validate_native(self) -> Result<NativeEncoding, EncodingError> {
        if self.version != Self::VERSION {
            return Err(EncodingError::Version(self.version));
        }
        if self.codec != Self::NATIVE_KTX2 {
            return Err(EncodingError::Codec(self.codec));
        }
        let format = TextureFormat::from_vk_format(self.payload)
            .ok_or(EncodingError::Payload(self.payload))?;
        if format.wgpu_format().is_none() {
            return Err(EncodingError::Payload(self.payload));
        }
        let decode = match self.decode {
            0 => Decode::Direct,
            1 => Decode::NormalXyzUnorm,
            2 => Decode::NormalXyUnorm,
            3 => Decode::ScalarRed,
            4 => Decode::HeightU16Rg8,
            _ => return Err(EncodingError::Decode(self.decode)),
        };
        let sampling = match self.sampling {
            0 => Sampling::Filtering,
            1 => Sampling::NonFiltering,
            2 => Sampling::TexelLoad,
            _ => return Err(EncodingError::Sampling(self.sampling)),
        };
        let compatible = match decode {
            Decode::Direct => true,
            Decode::ScalarRed => !format.is_srgb(),
            Decode::NormalXyzUnorm => format.has_linear_unorm_xyz(),
            Decode::NormalXyUnorm => format.has_linear_unorm_xy(),
            Decode::HeightU16Rg8 => {
                format == TextureFormat::Rg8Unorm && sampling == Sampling::TexelLoad
            }
        };
        if !compatible {
            return Err(EncodingError::Contract);
        }
        Ok(NativeEncoding {
            format,
            decode,
            sampling,
        })
    }
}

/// A recognized native payload and shader contract.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[non_exhaustive]
pub struct NativeEncoding {
    /// Exact hardware format.
    pub format: TextureFormat,
    /// Channel interpretation.
    pub decode: Decode,
    /// Shader sampling requirements.
    pub sampling: Sampling,
}

/// Reason a candidate's manifest encoding cannot be used as native KTX2.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum EncodingError {
    /// Unknown schema version.
    Version(u16),
    /// Unknown or non-native codec identifier.
    Codec(u16),
    /// Unknown or offline-only payload format.
    Payload(u32),
    /// Unknown decode identifier.
    Decode(u16),
    /// Unknown sampling identifier.
    Sampling(u16),
    /// Format, decoding and sampling cannot implement the requested semantics.
    Contract,
}

impl std::fmt::Display for EncodingError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Version(value) => write!(f, "unsupported texture encoding version {value}"),
            Self::Codec(value) => write!(f, "unsupported texture codec {value}"),
            Self::Payload(value) => write!(f, "unsupported native texture payload {value}"),
            Self::Decode(value) => write!(f, "unsupported texture decode {value}"),
            Self::Sampling(value) => write!(f, "unsupported texture sampling {value}"),
            Self::Contract => f.write_str("incompatible texture format, decode, or sampling"),
        }
    }
}

impl std::error::Error for EncodingError {}
