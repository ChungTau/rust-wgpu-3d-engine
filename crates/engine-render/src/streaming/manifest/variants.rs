use std::fmt;

use super::super::codec::{Decode, EncodingError, GpuUnsupported, NativeEncoding, TextureFormat};
use super::super::ktx2::{self, PackedTexture};
use super::super::{Entry, Key, PayloadMeta};
use super::{CookedTexture, SourcePrecision, TextureRole, TextureVariant, Transfer};

/// Effective device capabilities needed to choose a native texture variant.
#[derive(Clone, Copy, Debug)]
pub struct GpuCaps {
    /// Features offered by the adapter before device creation.
    pub adapter_features: wgpu::Features,
    /// Features actually enabled on this device.
    pub device_features: wgpu::Features,
    /// Effective device maximum texture dimension on either axis.
    pub max_texture_dimension_2d: u32,
}

/// A preferred or fallback texture variant admitted for native GPU upload.
#[derive(Clone, Copy, Debug)]
pub struct SelectedVariant<'a> {
    /// The requested blob and identity.
    pub variant: &'a TextureVariant,
    /// The exact format, sampling and shader decode contract.
    pub encoding: NativeEncoding,
    /// The format usable on the supplying device.
    pub format: wgpu::TextureFormat,
}

/// Why a variant cannot participate in the current native texture path.
#[derive(Debug)]
#[non_exhaustive]
pub enum VariantError {
    /// The payload or decoding identity is unsupported or internally inconsistent.
    Encoding(EncodingError),
    /// The recognized encoding disagrees with a role, dimension or raw contract.
    Invalid(&'static str),
    /// An admission bound was exceeded.
    Limit(&'static str),
    /// The device limits cannot represent this variant's full-resolution base.
    DeviceDimension,
    /// The effective adapter/device capabilities cannot use the native format.
    Gpu(GpuUnsupported),
    /// The pack directory is missing an entry or its ranges disagree with metadata.
    Directory(Key),
    /// KTX2 preflight failed.
    Ktx2(ktx2::Error),
}

impl fmt::Display for VariantError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Encoding(error) => error.fmt(f),
            Self::Invalid(field) => write!(f, "invalid texture variant {field}"),
            Self::Limit(field) => write!(f, "texture variant exceeds {field} limit"),
            Self::DeviceDimension => {
                f.write_str("texture base exceeds the effective device extent")
            }
            Self::Gpu(error) => write!(f, "native texture format is unavailable: {error:?}"),
            Self::Directory(key) => write!(f, "texture variant disagrees with pack entry {key:?}"),
            Self::Ktx2(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for VariantError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Encoding(error) => Some(error),
            Self::Ktx2(error) => Some(error),
            _ => None,
        }
    }
}

impl TextureVariant {
    /// Validate every native directory range using the declared shape and identity.
    ///
    /// Looks up entries only. Validate the authenticated KTX2 prefix through
    /// [`PackedTexture`] before requesting or uploading its mip bytes.
    pub fn preflight(
        &self,
        limits: ktx2::Limits,
        mut lookup: impl FnMut(Key) -> Option<Entry>,
    ) -> Result<(), VariantError> {
        let native = self
            .encoding
            .validate_native()
            .map_err(VariantError::Encoding)?;
        let levels = self.check_shape(limits)?;
        self.check_native_shape(native)?;
        let prefix_key = self.key.prefix_key();
        let prefix = lookup(prefix_key).ok_or(VariantError::Directory(prefix_key))?;
        self.key
            .check_prefix_entry(&prefix, self.blob_len, limits)
            .map_err(VariantError::Ktx2)?;
        let index_end =
            ktx2::HEADER_BYTES as u64 + u64::from(levels) * ktx2::LEVEL_INDEX_BYTES as u64;
        let bytes_per_block = u64::from(native.format.block_bytes());
        let alignment = bytes_per_block * (4 >> bytes_per_block.trailing_zeros().min(2));
        if prefix.stored <= index_end || !prefix.stored.is_multiple_of(alignment) {
            return Err(VariantError::Directory(prefix_key));
        }
        let mut end = prefix.stored;
        for level in (0..levels).rev() {
            let key = self.key.mip_key(level);
            let entry = lookup(key).ok_or(VariantError::Directory(key))?;
            let [width, height] = mip_extent(self.base_dimensions, level);
            let layout = native
                .format
                .block_layout(width, height)
                .ok_or(VariantError::Limit("block layout"))?;
            if layout.bytes > limits.max_level_bytes {
                return Err(VariantError::Limit("mip bytes"));
            }
            let offset = end
                .checked_next_multiple_of(alignment)
                .ok_or(VariantError::Limit("mip offset"))?;
            end = offset
                .checked_add(layout.bytes)
                .ok_or(VariantError::Limit("mip bytes"))?;
            if entry.key != key
                || entry.payload != PayloadMeta::BYTES
                || entry.stored != layout.bytes
                || entry.decoded != layout.bytes
                || prefix.offset.checked_add(offset) != Some(entry.offset)
                || end > self.blob_len
            {
                return Err(VariantError::Directory(key));
            }
        }
        if end != self.blob_len {
            return Err(VariantError::Directory(prefix_key));
        }
        Ok(())
    }

    /// Confirm authenticated native metadata matches this manifest reference.
    pub fn check_packed(&self, packed: &PackedTexture) -> Result<(), VariantError> {
        let native = self
            .encoding
            .validate_native()
            .map_err(VariantError::Encoding)?;
        let metadata = packed.metadata();
        let [width, height] = self.base_dimensions;
        if packed.encoding() != native
            || metadata.dimensions() != (width, height)
            || metadata.blob_len() != self.blob_len
            || packed.mip_entry(0).map(|entry| entry.key) != Some(self.key.mip_key(0))
        {
            return Err(VariantError::Invalid("authenticated blob identity"));
        }
        self.check_native_shape(native)
    }

    pub(super) fn check_shape(&self, limits: ktx2::Limits) -> Result<u32, VariantError> {
        let [width, height] = self.base_dimensions;
        let levels = u32::BITS - width.max(height).leading_zeros();
        if width == 0 || height == 0 || self.tail_base >= levels || self.blob_len == 0 {
            return Err(VariantError::Invalid(
                "dimensions, tail level or blob bytes",
            ));
        }
        if width.max(height) > limits.max_dimension || levels > limits.max_levels {
            return Err(VariantError::Limit("dimensions or mip count"));
        }
        if self.blob_len > limits.max_blob_bytes {
            return Err(VariantError::Limit("blob bytes"));
        }
        Ok(levels)
    }

    fn check_native_shape(&self, native: NativeEncoding) -> Result<(), VariantError> {
        if self.tail_base
            >= u32::BITS
                - self.base_dimensions[0]
                    .max(self.base_dimensions[1])
                    .leading_zeros()
        {
            return Err(VariantError::Invalid("tail level"));
        }
        for level in 0..=self.tail_base {
            let [width, height] = mip_extent(self.base_dimensions, level);
            if !native.format.can_be_gpu_base(width, height) {
                return Err(VariantError::Invalid("unaligned physical mip base"));
            }
        }
        Ok(())
    }

    pub(super) fn check_native_contract(
        &self,
        texture: &CookedTexture,
        fallback: bool,
    ) -> Result<NativeEncoding, VariantError> {
        let native = self
            .encoding
            .validate_native()
            .map_err(VariantError::Encoding)?;
        if fallback && native.format.is_compressed() {
            return Err(VariantError::Invalid("raw fallback format"));
        }
        if native.format.is_srgb() != (texture.transfer == Transfer::Srgb) {
            return Err(VariantError::Invalid("transfer"));
        }
        if !compatible_role(texture, native, fallback) {
            return Err(VariantError::Invalid("role, channels or decode"));
        }
        if texture.exact_height
            && (texture.target_dimensions != texture.source_dimensions
                || self.base_dimensions != texture.source_dimensions
                || !compatible_height(texture.source_precision, native))
        {
            return Err(VariantError::Invalid(
                "exact height precision or dimensions",
            ));
        }
        self.check_native_shape(native)?;
        if !extent_fits(texture.target_dimensions, texture.source_dimensions) {
            return Err(VariantError::Invalid("source or target image dimensions"));
        }
        if !extent_fits(self.base_dimensions, texture.target_dimensions) {
            return Err(VariantError::Invalid("base exceeds logical target"));
        }
        Ok(native)
    }
}

pub(super) fn extent_fits(extent: [u32; 2], limit: [u32; 2]) -> bool {
    extent
        .into_iter()
        .zip(limit)
        .all(|(size, bound)| size > 0 && size <= bound)
}

impl CookedTexture {
    /// Preferred alternatives followed by the independently usable raw fallback.
    pub fn candidates(&self) -> impl Iterator<Item = &TextureVariant> {
        self.preferred.iter().chain(std::iter::once(&self.fallback))
    }

    /// Select the first compatible native variant for the supplied capabilities.
    ///
    /// Inspect ordered rejections through the callback. Directory and payload
    /// failures can be handled using [`Self::native_candidate`] over subsequent
    /// [`Self::candidates`].
    pub fn select_native(
        &self,
        caps: GpuCaps,
        mut format_features: impl FnMut(wgpu::TextureFormat) -> wgpu::TextureFormatFeatures,
        mut rejected: impl FnMut(&TextureVariant, VariantError),
    ) -> Option<SelectedVariant<'_>> {
        for variant in self.candidates() {
            match self.native_candidate(variant, caps, &mut format_features) {
                Ok(selected) => return Some(selected),
                Err(error) => rejected(variant, error),
            }
        }
        None
    }

    /// Check one candidate from this texture's preference list.
    pub fn native_candidate<'a>(
        &self,
        variant: &'a TextureVariant,
        caps: GpuCaps,
        mut format_features: impl FnMut(wgpu::TextureFormat) -> wgpu::TextureFormatFeatures,
    ) -> Result<SelectedVariant<'a>, VariantError> {
        let encoding = variant.check_native_contract(self, variant.key == self.fallback.key)?;
        if variant
            .base_dimensions
            .iter()
            .any(|&size| size > caps.max_texture_dimension_2d)
        {
            return Err(VariantError::DeviceDimension);
        }
        let format = encoding
            .format
            .wgpu_format()
            .ok_or(VariantError::Gpu(GpuUnsupported::OfflineFormat))?;
        let format = encoding
            .format
            .gpu_eligibility(
                encoding.sampling,
                caps.adapter_features,
                caps.device_features,
                format_features(format),
            )
            .map_err(VariantError::Gpu)?;
        Ok(SelectedVariant {
            variant,
            encoding,
            format,
        })
    }
}

fn mip_extent(base: [u32; 2], level: u32) -> [u32; 2] {
    base.map(|size| (size >> level).max(1))
}

fn compatible_role(texture: &CookedTexture, native: NativeEncoding, fallback: bool) -> bool {
    use TextureFormat as F;
    let NativeEncoding { format, decode, .. } = native;
    match texture.role {
        TextureRole::BaseColor | TextureRole::Emissive => {
            decode == Decode::Direct && (!texture.has_alpha || format != F::Etc2Rgb8UnormSrgb)
        }
        TextureRole::Normal => {
            decode == Decode::NormalXyzUnorm || (!fallback && decode == Decode::NormalXyUnorm)
        }
        TextureRole::MetallicRoughness | TextureRole::Orm => {
            decode == Decode::Direct
                && matches!(
                    format,
                    F::Rgba8Unorm
                        | F::Bc7RgbaUnorm
                        | F::Etc2Rgb8Unorm
                        | F::Etc2Rgba8Unorm
                        | F::Astc4x4Unorm
                        | F::Astc5x5Unorm
                        | F::Astc6x6Unorm
                        | F::Astc8x8Unorm
                )
        }
        TextureRole::Occlusion => {
            matches!(decode, Decode::Direct | Decode::ScalarRed) && !hdr_format(format)
        }
        TextureRole::AlphaMask | TextureRole::Roughness | TextureRole::Metallic => {
            decode == Decode::ScalarRed && !hdr_format(format)
        }
        TextureRole::Height | TextureRole::Displacement => {
            matches!(decode, Decode::ScalarRed | Decode::HeightU16Rg8)
        }
        TextureRole::EnvironmentHdr => {
            decode == Decode::Direct
                && hdr_format(format)
                && (!texture.signed_hdr
                    || matches!(format, F::Rgba16Float | F::Rgba32Float | F::Bc6hRgbFloat))
        }
    }
}

fn hdr_format(format: TextureFormat) -> bool {
    use TextureFormat as F;
    matches!(
        format,
        F::Rgba16Float
            | F::Rgba32Float
            | F::Bc6hRgbUfloat
            | F::Bc6hRgbFloat
            | F::Astc4x4Hdr
            | F::Astc5x5Hdr
            | F::Astc6x6Hdr
            | F::Astc8x8Hdr
    )
}

fn compatible_height(precision: SourcePrecision, native: NativeEncoding) -> bool {
    use TextureFormat as F;
    match precision {
        SourcePrecision::Unorm(1..=8) => {
            native.decode == Decode::ScalarRed && native.format == F::R8Unorm
        }
        SourcePrecision::Unorm(9..=16) => native.decode == Decode::HeightU16Rg8,
        SourcePrecision::Float(16) => {
            native.decode == Decode::ScalarRed && matches!(native.format, F::R16Float | F::R32Float)
        }
        SourcePrecision::Float(32) => {
            native.decode == Decode::ScalarRed && native.format == F::R32Float
        }
        _ => false,
    }
}
