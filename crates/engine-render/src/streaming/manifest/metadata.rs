use std::collections::HashSet;

use engine_core::{AlphaMode, Color, MaterialDesc};

use super::super::codec::{EncodingError, Sampling, TextureEncoding};
use super::super::geometry::{GeometryIndex, INDEX_PAYLOAD};
use super::super::{Entry, Key, Pack, PageLease, ResourceKey, SourceId};
use super::variants::extent_fits;
use super::wire::{Reader, Writer, check_label, count, reserve};
use super::{
    AssetKey, AssetManifest, CookedTexture, EncodedPage, Error, GeometryRef, Limits, MagFilter,
    Material, MaterialBindings, MinFilter, Sampler, SourcePrecision, TextureBinding, TextureRole,
    TextureVariant, Transfer, VariantError, WrapMode, check_lease, read_page,
};

const MAGIC: &[u8; 8] = b"W3DMAN01";
pub(super) const HEADER_BYTES: u64 = 37;
const MIN_MATERIAL_BYTES: usize = 60;
const VARIANT_BYTES: usize = 36;
const MIN_TEXTURE_BYTES: usize = 69;

impl AssetManifest {
    /// Check semantic fields, logical references, identity uniqueness and limits.
    pub fn validate(&self, limits: Limits) -> Result<(), Error> {
        count(self.textures.len(), limits.max_textures, "logical textures")?;
        count(self.materials.len(), limits.max_materials, "materials")?;
        if let Some(geometry) = self.geometry {
            geometry.validate(limits)?;
        } else if !self.materials.is_empty() {
            return Err(Error::Invalid("materials without scene geometry"));
        }

        let mut total_variants = 0u32;
        for texture in &self.textures {
            let preferred = count(
                texture.preferred.len(),
                limits.max_variants,
                "texture variants",
            )?;
            total_variants = total_variants
                .checked_add(preferred)
                .and_then(|total| total.checked_add(1))
                .filter(|&total| total <= limits.max_variants)
                .ok_or(Error::Limit("texture variants"))?;
        }
        let mut variants = HashSet::new();
        variants
            .try_reserve(total_variants as usize)
            .map_err(|_| Error::Allocation)?;
        for texture in &self.textures {
            validate_texture(texture, limits)?;
            for variant in texture.candidates() {
                if variant.key != self.key.variant(variant.key.variant)
                    || !variants.insert(variant.key)
                {
                    return Err(Error::Invalid("duplicate or foreign texture variant key"));
                }
                variant
                    .check_shape(limits.ktx2)
                    .map_err(|error| Error::Variant(variant.key, error))?;
                let fallback = variant.key == texture.fallback.key;
                if let Err(error) = variant.check_native_contract(texture, fallback)
                    && (fallback || !is_opaque(&error))
                {
                    return Err(Error::Variant(variant.key, error));
                }
            }
        }

        let mut material_ids = HashSet::new();
        material_ids
            .try_reserve(self.materials.len())
            .map_err(|_| Error::Allocation)?;
        for material in &self.materials {
            if !material_ids.insert(material.source_index) {
                return Err(Error::Invalid("duplicate material source ID"));
            }
            validate_material(material, &self.textures, limits)?;
        }
        Ok(())
    }

    /// Check the referenced geometry and recognized native texture directory ranges.
    ///
    /// The lookup returns copied directory entries and does not read any payload.
    /// Unknown preferred codecs are retained in the manifest and skipped here.
    pub fn preflight(
        &self,
        limits: Limits,
        mut lookup: impl FnMut(Key) -> Option<Entry>,
    ) -> Result<(), Error> {
        self.validate(limits)?;
        if let Some(geometry) = self.geometry {
            let key = geometry.page_key(self.key);
            let entry = lookup(key).ok_or(Error::Directory(key))?;
            if entry.payload == INDEX_PAYLOAD {
                GeometryIndex::check_entry(self.key, geometry, &entry, limits)?;
            } else {
                geometry.check_entry(self.key, &entry, limits)?;
            }
        }
        for texture in &self.textures {
            for variant in texture.candidates() {
                if variant.encoding.validate_native().is_ok() {
                    variant
                        .preflight(limits.ktx2, &mut lookup)
                        .map_err(|error| Error::Variant(variant.key, error))?;
                }
            }
        }
        Ok(())
    }

    /// Encode checked metadata in the deterministic version 1 byte layout.
    pub fn encode(&self, limits: Limits) -> Result<Vec<u8>, Error> {
        self.validate(limits)?;
        let mut writer = Writer::new(MAGIC, limits.max_manifest_bytes)?;
        writer.u64(self.key.asset)?;
        writer.u64(self.key.revision)?;
        writer.flag(self.geometry.is_some())?;
        if let Some(reference) = self.geometry {
            writer.u32(reference.part)?;
            writer.u64(reference.bytes)?;
        }
        writer.u32(self.materials.len() as u32)?;
        for material in &self.materials {
            write_material(&mut writer, material, limits)?;
        }
        writer.u32(self.textures.len() as u32)?;
        for texture in &self.textures {
            encode_texture_record(&mut writer, texture, limits)?;
        }
        Ok(writer.bytes)
    }

    /// Decode a bounded cooked manifest and validate all its logical references.
    pub fn decode(bytes: &[u8], limits: Limits) -> Result<Self, Error> {
        let mut reader = Reader::new(bytes, MAGIC, limits.max_manifest_bytes)?;
        let key = AssetKey {
            asset: reader.u64()?,
            revision: reader.u64()?,
        };
        let geometry = reader
            .flag()?
            .then(|| -> Result<GeometryRef, Error> {
                Ok(GeometryRef {
                    part: reader.u32()?,
                    bytes: reader.u64()?,
                })
            })
            .transpose()?;
        let material_count = reader.count(limits.max_materials, MIN_MATERIAL_BYTES, "materials")?;
        let mut materials = reserve(material_count)?;
        for _ in 0..material_count {
            materials.push(read_material(&mut reader, limits)?);
        }
        let texture_count =
            reader.count(limits.max_textures, MIN_TEXTURE_BYTES, "logical textures")?;
        let mut textures = reserve(texture_count)?;
        let mut remaining = limits.max_variants;
        for _ in 0..texture_count {
            textures.push(read_texture(&mut reader, key, limits, &mut remaining)?);
        }
        reader.finish()?;
        let manifest = Self {
            key,
            geometry,
            materials,
            textures,
        };
        manifest.validate(limits)?;
        Ok(manifest)
    }

    /// Encode this manifest as a typed Kind 2 pack page.
    pub fn encode_page(&self, limits: Limits) -> Result<EncodedPage, Error> {
        Ok(EncodedPage::new(
            self.key.manifest_key(),
            self.encode(limits)?,
        ))
    }

    /// Read and authenticate just the manifest page from a synchronous pack.
    pub fn read(pack: &Pack, key: AssetKey, limits: Limits) -> Result<Self, Error> {
        let address = key.manifest_key();
        let entry = pack.entry(address).ok_or(Error::Directory(address))?;
        key.check_manifest_entry(entry, limits)?;
        Self::decode_for_key(key, &read_page(pack, entry)?, limits)
    }

    /// Decode a checked manifest lease from the supplied source registration.
    pub fn from_lease(
        source: SourceId,
        key: AssetKey,
        limits: Limits,
        lease: &PageLease,
        lookup: impl FnMut(ResourceKey) -> Option<Entry>,
    ) -> Result<Self, Error> {
        let entry = check_lease(source, key.manifest_key(), lease, lookup)?;
        key.check_manifest_entry(&entry, limits)?;
        Self::decode_for_key(key, lease.bytes(), limits)
    }

    fn decode_for_key(key: AssetKey, bytes: &[u8], limits: Limits) -> Result<Self, Error> {
        let manifest = Self::decode(bytes, limits)?;
        if manifest.key != key {
            return Err(Error::Directory(key.manifest_key()));
        }
        Ok(manifest)
    }
}

fn is_opaque(error: &VariantError) -> bool {
    matches!(
        error,
        VariantError::Encoding(
            EncodingError::Version(_)
                | EncodingError::Codec(_)
                | EncodingError::Payload(_)
                | EncodingError::Decode(_)
                | EncodingError::Sampling(_)
        )
    )
}

fn validate_texture(texture: &CookedTexture, limits: Limits) -> Result<(), Error> {
    check_label(texture.name.as_deref(), limits.max_label_bytes)?;
    if texture.source_dimensions.contains(&0) || texture.target_dimensions.contains(&0) {
        return Err(Error::Invalid("source or target image dimensions"));
    }
    if texture
        .source_dimensions
        .iter()
        .any(|&value| value > limits.max_source_dimension)
        || texture
            .target_dimensions
            .iter()
            .any(|&value| value > limits.ktx2.max_dimension)
    {
        return Err(Error::Limit("source or target image dimensions"));
    }
    let color = matches!(texture.role, TextureRole::BaseColor | TextureRole::Emissive);
    let mask = matches!(
        texture.role,
        TextureRole::BaseColor | TextureRole::AlphaMask
    );
    let hdr = texture.role == TextureRole::EnvironmentHdr;
    let height = matches!(
        texture.role,
        TextureRole::Height | TextureRole::Displacement
    );
    if color != (texture.transfer == Transfer::Srgb)
        || (texture.has_alpha && !color)
        || (texture.exact_height && !height)
        || (texture.exact_height && texture.target_dimensions != texture.source_dimensions)
        || (texture.signed_hdr && !hdr)
        || (hdr && !matches!(texture.source_precision, SourcePrecision::Float(_)))
        || !matches!(
            texture.source_precision,
            SourcePrecision::Unorm(1..=16) | SourcePrecision::Float(16 | 32)
        )
        || texture
            .alpha_cutoff
            .is_some_and(|cutoff| !mask || !cutoff.is_finite() || cutoff < 0.0)
        || texture
            .environment_sh
            .is_some_and(|sh| !hdr || !sh.into_iter().flatten().all(f32::is_finite))
    {
        return Err(Error::Invalid("authored texture semantics"));
    }
    if !extent_fits(texture.target_dimensions, texture.source_dimensions) {
        return Err(Error::Invalid("source or target image dimensions"));
    }
    Ok(())
}

fn validate_material(
    material: &Material,
    textures: &[CookedTexture],
    limits: Limits,
) -> Result<(), Error> {
    let factors = &material.factors;
    check_label(factors.name.as_deref(), limits.max_label_bytes)?;
    if [
        factors.base_color_texture,
        factors.metallic_roughness_texture,
        factors.normal_texture,
        factors.occlusion_texture,
    ]
    .iter()
    .any(Option::is_some)
    {
        return Err(Error::Invalid("material image index in factors"));
    }
    if !factors
        .base_color
        .to_array()
        .into_iter()
        .chain(factors.emissive.to_array())
        .all(f32::is_finite)
        || ![
            factors.metallic,
            factors.roughness,
            factors.occlusion_strength,
        ]
        .into_iter()
        .all(|value| (0.0..=1.0).contains(&value))
        || !factors.normal_scale.is_finite()
        || matches!(factors.alpha_mode, AlphaMode::Mask(value) if !value.is_finite() || value < 0.0)
    {
        return Err(Error::Invalid("material factors or alpha cutoff"));
    }
    let bindings = material.bindings;
    for (binding, role) in [
        (bindings.base_color, TextureRole::BaseColor),
        (bindings.metallic_roughness, TextureRole::MetallicRoughness),
        (bindings.normal, TextureRole::Normal),
        (bindings.occlusion, TextureRole::Occlusion),
        (bindings.emissive, TextureRole::Emissive),
    ] {
        if let Some(binding) = binding {
            let texture = textures
                .get(binding.texture as usize)
                .ok_or(Error::Invalid("material texture reference"))?;
            let shared_orm = texture.role == TextureRole::Orm
                && matches!(
                    role,
                    TextureRole::MetallicRoughness | TextureRole::Occlusion
                );
            if binding.tex_coord != 0 || (texture.role != role && !shared_orm) {
                return Err(Error::Invalid("material texture role or coordinate set"));
            }
            let linear = binding.sampler.mag_filter == Some(MagFilter::Linear)
                || matches!(
                    binding.sampler.min_filter,
                    Some(
                        MinFilter::Linear
                            | MinFilter::LinearMipmapNearest
                            | MinFilter::NearestMipmapLinear
                            | MinFilter::LinearMipmapLinear
                    )
                );
            if linear
                && texture.candidates().any(|variant| {
                    variant
                        .encoding
                        .validate_native()
                        .is_ok_and(|native| native.sampling == Sampling::NonFiltering)
                })
            {
                return Err(Error::Invalid(
                    "material filtering conflicts with texture sampling",
                ));
            }
        }
    }
    Ok(())
}

fn write_material(writer: &mut Writer, material: &Material, limits: Limits) -> Result<(), Error> {
    writer.maybe_u32(material.source_index)?;
    let factors = &material.factors;
    writer.label(factors.name.as_deref(), limits.max_label_bytes)?;
    writer.floats(factors.base_color.to_array())?;
    match factors.alpha_mode {
        AlphaMode::Opaque => writer.u8(0)?,
        AlphaMode::Mask(cutoff) => {
            writer.u8(1)?;
            writer.f32(cutoff)?;
        }
        AlphaMode::Blend => writer.u8(2)?,
    }
    writer.flag(factors.double_sided)?;
    writer.floats([
        factors.metallic,
        factors.roughness,
        factors.normal_scale,
        factors.occlusion_strength,
    ])?;
    writer.floats(factors.emissive.to_array())?;
    let bindings = material.bindings;
    for binding in [
        bindings.base_color,
        bindings.metallic_roughness,
        bindings.normal,
        bindings.occlusion,
        bindings.emissive,
    ] {
        writer.flag(binding.is_some())?;
        if let Some(binding) = binding {
            writer.u32(binding.texture)?;
            writer.u32(binding.tex_coord)?;
            writer.u8(binding
                .sampler
                .mag_filter
                .map_or(0, |value| value as u8 + 1))?;
            writer.u8(binding
                .sampler
                .min_filter
                .map_or(0, |value| value as u8 + 1))?;
            writer.u8(binding.sampler.wrap_s as u8)?;
            writer.u8(binding.sampler.wrap_t as u8)?;
        }
    }
    Ok(())
}

fn read_material(reader: &mut Reader<'_>, limits: Limits) -> Result<Material, Error> {
    let source_index = reader.maybe_u32()?;
    let name = reader.label(limits.max_label_bytes)?;
    let base_color = Color::from_array(reader.floats()?);
    let alpha_mode = match reader.u8()? {
        0 => AlphaMode::Opaque,
        1 => AlphaMode::Mask(reader.f32()?),
        2 => AlphaMode::Blend,
        _ => return Err(Error::Invalid("material alpha mode")),
    };
    let double_sided = reader.flag()?;
    let [metallic, roughness, normal_scale, occlusion_strength] = reader.floats()?;
    let emissive = Color::from_array(reader.floats()?);
    let mut binding = || -> Result<Option<TextureBinding>, Error> {
        if !reader.flag()? {
            return Ok(None);
        }
        let texture = reader.u32()?;
        let tex_coord = reader.u32()?;
        let mag_filter = match reader.u8()? {
            0 => None,
            1 => Some(MagFilter::Nearest),
            2 => Some(MagFilter::Linear),
            _ => return Err(Error::Invalid("magnification filter")),
        };
        let min_filter = match reader.u8()? {
            0 => None,
            1 => Some(MinFilter::Nearest),
            2 => Some(MinFilter::Linear),
            3 => Some(MinFilter::NearestMipmapNearest),
            4 => Some(MinFilter::LinearMipmapNearest),
            5 => Some(MinFilter::NearestMipmapLinear),
            6 => Some(MinFilter::LinearMipmapLinear),
            _ => return Err(Error::Invalid("minification filter")),
        };
        let wrap_s = read_wrap(reader)?;
        let wrap_t = read_wrap(reader)?;
        Ok(Some(TextureBinding {
            texture,
            tex_coord,
            sampler: Sampler {
                mag_filter,
                min_filter,
                wrap_s,
                wrap_t,
            },
        }))
    };
    Ok(Material {
        source_index,
        factors: MaterialDesc {
            name,
            base_color,
            alpha_mode,
            double_sided,
            metallic,
            roughness,
            normal_scale,
            occlusion_strength,
            emissive,
            ..MaterialDesc::default()
        },
        bindings: MaterialBindings {
            base_color: binding()?,
            metallic_roughness: binding()?,
            normal: binding()?,
            occlusion: binding()?,
            emissive: binding()?,
        },
    })
}

fn read_wrap(reader: &mut Reader<'_>) -> Result<WrapMode, Error> {
    match reader.u8()? {
        0 => Ok(WrapMode::Repeat),
        1 => Ok(WrapMode::MirroredRepeat),
        2 => Ok(WrapMode::ClampToEdge),
        _ => Err(Error::Invalid("wrap mode")),
    }
}

fn encode_texture_record(
    writer: &mut Writer,
    texture: &CookedTexture,
    limits: Limits,
) -> Result<(), Error> {
    writer.label(texture.name.as_deref(), limits.max_label_bytes)?;
    writer.u8(texture.role as u8)?;
    writer.u8(texture.transfer as u8)?;
    let (precision, bits) = match texture.source_precision {
        SourcePrecision::Unorm(bits) => (0, bits),
        SourcePrecision::Float(bits) => (1, bits),
    };
    writer.u8(precision)?;
    writer.u8(bits)?;
    for value in texture
        .source_dimensions
        .into_iter()
        .chain(texture.target_dimensions)
    {
        writer.u32(value)?;
    }
    writer.flag(texture.has_alpha)?;
    writer.flag(texture.exact_height)?;
    writer.flag(texture.signed_hdr)?;
    writer.flag(texture.alpha_cutoff.is_some())?;
    if let Some(cutoff) = texture.alpha_cutoff {
        writer.f32(cutoff)?;
    }
    writer.flag(texture.environment_sh.is_some())?;
    if let Some(sh) = texture.environment_sh {
        writer.floats(sh.into_iter().flatten())?;
    }
    writer.u32(texture.preferred.len() as u32)?;
    for variant in texture.candidates() {
        write_variant(writer, variant)?;
    }
    Ok(())
}

fn read_texture(
    reader: &mut Reader<'_>,
    key: AssetKey,
    limits: Limits,
    remaining: &mut u32,
) -> Result<CookedTexture, Error> {
    let name = reader.label(limits.max_label_bytes)?;
    let role = match reader.u8()? {
        0 => TextureRole::BaseColor,
        1 => TextureRole::Emissive,
        2 => TextureRole::Normal,
        3 => TextureRole::MetallicRoughness,
        4 => TextureRole::Orm,
        5 => TextureRole::Occlusion,
        6 => TextureRole::AlphaMask,
        7 => TextureRole::Roughness,
        8 => TextureRole::Metallic,
        9 => TextureRole::Height,
        10 => TextureRole::Displacement,
        11 => TextureRole::EnvironmentHdr,
        _ => return Err(Error::Invalid("texture role")),
    };
    let transfer = match reader.u8()? {
        0 => Transfer::Linear,
        1 => Transfer::Srgb,
        _ => return Err(Error::Invalid("texture transfer")),
    };
    let source_precision = match (reader.u8()?, reader.u8()?) {
        (0, bits) => SourcePrecision::Unorm(bits),
        (1, bits) => SourcePrecision::Float(bits),
        _ => return Err(Error::Invalid("source precision")),
    };
    let source_dimensions = [reader.u32()?, reader.u32()?];
    let target_dimensions = [reader.u32()?, reader.u32()?];
    let has_alpha = reader.flag()?;
    let exact_height = reader.flag()?;
    let signed_hdr = reader.flag()?;
    let alpha_cutoff = reader.flag()?.then(|| reader.f32()).transpose()?;
    let environment_sh = if reader.flag()? {
        let mut sh = [[0.0; 3]; 9];
        for value in &mut sh {
            *value = reader.floats()?;
        }
        Some(sh)
    } else {
        None
    };
    *remaining = remaining
        .checked_sub(1)
        .ok_or(Error::Limit("texture variants"))?;
    let count = reader.count(*remaining, VARIANT_BYTES, "texture variants")?;
    *remaining -= count as u32;
    let mut preferred = reserve(count)?;
    for _ in 0..count {
        preferred.push(read_variant(reader, key)?);
    }
    let fallback = read_variant(reader, key)?;
    Ok(CookedTexture {
        name,
        role,
        transfer,
        source_precision,
        source_dimensions,
        target_dimensions,
        has_alpha,
        alpha_cutoff,
        exact_height,
        signed_hdr,
        environment_sh,
        preferred,
        fallback,
    })
}

fn write_variant(writer: &mut Writer, variant: &TextureVariant) -> Result<(), Error> {
    writer.u32(variant.key.variant)?;
    writer.u16(variant.encoding.version)?;
    writer.u16(variant.encoding.codec)?;
    writer.u32(variant.encoding.payload)?;
    writer.u16(variant.encoding.decode)?;
    writer.u16(variant.encoding.sampling)?;
    writer.u64(variant.blob_len)?;
    writer.u32(variant.base_dimensions[0])?;
    writer.u32(variant.base_dimensions[1])?;
    writer.u32(variant.tail_base)
}

fn read_variant(reader: &mut Reader<'_>, asset: AssetKey) -> Result<TextureVariant, Error> {
    Ok(TextureVariant {
        key: asset.variant(reader.u32()?),
        encoding: TextureEncoding {
            version: reader.u16()?,
            codec: reader.u16()?,
            payload: reader.u32()?,
            decode: reader.u16()?,
            sampling: reader.u16()?,
        },
        blob_len: reader.u64()?,
        base_dimensions: [reader.u32()?, reader.u32()?],
        tail_base: reader.u32()?,
    })
}
