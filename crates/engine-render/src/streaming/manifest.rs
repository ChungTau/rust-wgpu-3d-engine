//! Checked cooked scene metadata and independent geometry pages for R6 packs.
//!
//! These pages use deterministic little-endian V1 layouts. Image payloads live in
//! separate variant blobs. Discovering a scene or reconstructing its CPU geometry
//! never opens source images or fetches texture blocks.

use std::fmt;

use engine_core::{MaterialDesc, MeshError};

use super::codec::TextureEncoding;
use super::ktx2::{self, TextureVariantKey};
use super::{
    Entry, Key, Pack, PackError, PackWriter, PageLease, PageSpec, PayloadMeta, ResourceKey,
    SourceId,
};

pub(super) mod geometry;
mod metadata;
mod variants;
pub(super) mod wire;

pub use geometry::{Geometry, GeometryPrimitive, GeometryRef};
pub use variants::{GpuCaps, SelectedVariant, VariantError};

/// R6 page kind for the cooked asset manifest.
pub const MANIFEST_KIND: u16 = 2;
/// R6 page kind for independently readable cooked geometry.
pub const GEOMETRY_KIND: u16 = 5;

const TYPED_PAYLOAD: PayloadMeta = PayloadMeta {
    layout: 1,
    ..PayloadMeta::BYTES
};

/// Admission limits for metadata, geometry and native texture variants.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Limits {
    /// Maximum bytes in the manifest page.
    pub max_manifest_bytes: u64,
    /// Maximum bytes in one geometry page.
    pub max_geometry_bytes: u64,
    /// Maximum number of logical textures.
    pub max_textures: u32,
    /// Maximum total number of texture variants, including all fallbacks.
    pub max_variants: u32,
    /// Maximum number of material descriptions.
    pub max_materials: u32,
    /// Maximum number of distinct geometry meshes.
    pub max_meshes: u32,
    /// Maximum number of drawable primitives.
    pub max_primitives: u32,
    /// Maximum bytes in any single UTF-8 label.
    pub max_label_bytes: u32,
    /// Maximum source image dimension, independent of the cooked output size.
    pub max_source_dimension: u32,
    /// Bounds on cooked dimensions and native KTX2 prefix, level and blob sizes.
    pub ktx2: ktx2::Limits,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_manifest_bytes: 4 * 1024 * 1024,
            max_geometry_bytes: 64 * 1024 * 1024,
            max_textures: 4_096,
            max_variants: 16_384,
            max_materials: 8_192,
            max_meshes: 65_536,
            max_primitives: 262_144,
            max_label_bytes: 4_096,
            max_source_dimension: 65_536,
            ktx2: ktx2::Limits::default(),
        }
    }
}

/// Asset identity within the source registration's namespace.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct AssetKey {
    /// Logical asset identifier.
    pub asset: u64,
    /// Revision for all pages of this asset.
    pub revision: u64,
}

impl AssetKey {
    /// Construct a texture variant address under this asset revision.
    pub const fn variant(self, variant: u32) -> TextureVariantKey {
        TextureVariantKey {
            asset: self.asset,
            revision: self.revision,
            variant,
        }
    }

    /// Address of the independently readable manifest page.
    pub const fn manifest_key(self) -> Key {
        self.page_key(MANIFEST_KIND, 0)
    }

    /// Validate the directory record before requesting an R6 lease.
    pub fn check_manifest_entry(self, entry: &Entry, limits: Limits) -> Result<(), Error> {
        check_entry(
            entry,
            self.manifest_key(),
            metadata::HEADER_BYTES,
            limits.max_manifest_bytes,
            None,
        )
    }

    pub(super) const fn page_key(self, kind: u16, part: u32) -> Key {
        Key {
            asset: self.asset,
            revision: self.revision,
            variant: 0,
            kind,
            part,
        }
    }
}

/// One offline asset revision. A standalone texture asset has no scene geometry.
#[derive(Clone, Debug, PartialEq)]
pub struct AssetManifest {
    /// The identity repeated in the manifest payload.
    pub key: AssetKey,
    /// Independently readable scene geometry, if present.
    pub geometry: Option<GeometryRef>,
    /// Factors and texture bindings addressed by primitive material index.
    pub materials: Vec<Material>,
    /// Logical textures addressed by material texture bindings.
    pub textures: Vec<CookedTexture>,
}

/// One logical texture, including authored semantics and alternative payloads.
#[derive(Clone, Debug, PartialEq)]
pub struct CookedTexture {
    /// Optional source label. This string has no filesystem semantics.
    pub name: Option<String>,
    /// Purpose and interpretation of the sampled channels.
    pub role: TextureRole,
    /// Declared transfer of RGB or data. Alpha always remains linear.
    pub transfer: Transfer,
    /// Source component precision before cooking.
    pub source_precision: SourcePrecision,
    /// Original image dimensions.
    pub source_dimensions: [u32; 2],
    /// Requested compiler dimensions before any format-specific alignment.
    pub target_dimensions: [u32; 2],
    /// Whether color payloads need to retain an authored alpha channel.
    pub has_alpha: bool,
    /// Optional coverage target cutoff for color or standalone mask compilation.
    pub alpha_cutoff: Option<f32>,
    /// Whether height values and level-0 size must be preserved exactly.
    pub exact_height: bool,
    /// Whether the HDR source requires preserving negative components.
    pub signed_hdr: bool,
    /// Optional linear RGB diffuse environment coefficients in engine-core SH order.
    pub environment_sh: Option<[[f32; 3]; 9]>,
    /// Alternative encodings in preference order, including opaque future codecs.
    pub preferred: Vec<TextureVariant>,
    /// Independently usable uncompressed native KTX2 variant.
    pub fallback: TextureVariant,
}

/// One cooked byte payload and its GPU sampling contract.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TextureVariant {
    /// Unique variant identity within the asset revision.
    pub key: TextureVariantKey,
    /// Payload format, interpretation and sampling, with explicit version tags.
    pub encoding: TextureEncoding,
    /// Exact full blob length, including prefix and alignment padding.
    pub blob_len: u64,
    /// Logical dimensions of level zero after any offline resampling.
    pub base_dimensions: [u32; 2],
    /// Lowest-resolution level that may be used as the initial physical base.
    pub tail_base: u32,
}

/// Logical role of the texture independently of its payload codec.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
#[repr(u8)]
pub enum TextureRole {
    /// Linear base color after hardware sRGB transfer, with optional straight alpha.
    BaseColor = 0,
    /// Emission color after hardware sRGB transfer.
    Emissive = 1,
    /// Tangent-space normal.
    Normal = 2,
    /// Roughness in G and metalness in B.
    MetallicRoughness = 3,
    /// Occlusion in R, roughness in G and metalness in B.
    Orm = 4,
    /// Ambient occlusion in R.
    Occlusion = 5,
    /// Standalone linear cutoff mask in R.
    AlphaMask = 6,
    /// Standalone roughness in R.
    Roughness = 7,
    /// Standalone metalness in R.
    Metallic = 8,
    /// Height data.
    Height = 9,
    /// Displacement data.
    Displacement = 10,
    /// Linear equirectangular HDR environment.
    EnvironmentHdr = 11,
}

/// Transfer function of authored RGB or data.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum Transfer {
    /// Linear color or numeric data.
    Linear = 0,
    /// Standard sRGB RGB, with linear alpha.
    Srgb = 1,
}

/// Source precision per component before offline conversion.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SourcePrecision {
    /// Unsigned normalized source with this many bits per component.
    Unorm(u8),
    /// Floating-point source with this many bits per component.
    Float(u8),
}

/// Cooked material with scalar factors and separate texture bindings.
#[derive(Clone, Debug, PartialEq)]
pub struct Material {
    /// Original material ID, or `None` for the implicit source material.
    pub source_index: Option<u32>,
    /// Material factors and label. Image indices must be absent.
    pub factors: MaterialDesc,
    /// Typed references into [`AssetManifest::textures`].
    pub bindings: MaterialBindings,
}

/// All PBR texture uses of a cooked material.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct MaterialBindings {
    /// Base color or base color with alpha.
    pub base_color: Option<TextureBinding>,
    /// Roughness G and metalness B, optionally in an ORM texture.
    pub metallic_roughness: Option<TextureBinding>,
    /// Tangent-space normal.
    pub normal: Option<TextureBinding>,
    /// Ambient occlusion R, optionally in an ORM texture.
    pub occlusion: Option<TextureBinding>,
    /// Emissive color.
    pub emissive: Option<TextureBinding>,
}

/// Reference to a logical texture with binding-local UV and sampler state.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TextureBinding {
    /// Index into [`AssetManifest::textures`].
    pub texture: u32,
    /// Texture coordinate set. V1 accepts only UV0.
    pub tex_coord: u32,
    /// Sampler supplied by the material use, independent of the codec.
    pub sampler: Sampler,
}

/// Sampler rules, including whether a filter was omitted in the source.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Sampler {
    /// Magnification filter, when specified.
    pub mag_filter: Option<MagFilter>,
    /// Minification and mip filter, when specified.
    pub min_filter: Option<MinFilter>,
    /// Horizontal address mode.
    pub wrap_s: WrapMode,
    /// Vertical address mode.
    pub wrap_t: WrapMode,
}

/// Texture address mode along an axis.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[repr(u8)]
pub enum WrapMode {
    /// Repeat the normalized coordinate.
    #[default]
    Repeat = 0,
    /// Repeat with alternating mirrored periods.
    MirroredRepeat = 1,
    /// Clamp to the nearest edge.
    ClampToEdge = 2,
}

/// Magnification filtering mode.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum MagFilter {
    /// Nearest texel.
    Nearest = 0,
    /// Linear interpolation.
    Linear = 1,
}

/// Minification and mip selection mode.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum MinFilter {
    /// Nearest texel, without mip selection.
    Nearest = 0,
    /// Linear interpolation, without mip selection.
    Linear = 1,
    /// Nearest texel of the nearest mip.
    NearestMipmapNearest = 2,
    /// Linear interpolation in the nearest mip.
    LinearMipmapNearest = 3,
    /// Nearest texel with linear mip interpolation.
    NearestMipmapLinear = 4,
    /// Linear texel and mip interpolation.
    LinearMipmapLinear = 5,
}

/// Owned encoded page and the directory specification borrowing its own lifetime.
#[derive(Debug)]
pub struct EncodedPage {
    bytes: Vec<u8>,
    pages: [PageSpec<'static>; 1],
}

impl EncodedPage {
    fn new(key: Key, bytes: Vec<u8>) -> Self {
        let mut page = PageSpec::whole(key, bytes.len() as u64);
        page.payload = TYPED_PAYLOAD;
        Self {
            bytes,
            pages: [page],
        }
    }

    /// Encoded page payload.
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Directory spec for the independently readable page.
    pub fn spec(&self) -> &PageSpec<'_> {
        &self.pages[0]
    }

    /// Add the page to the offline writer, borrowing this owner until finish.
    pub fn push_to<'a>(&'a self, writer: &mut PackWriter<'a>) -> Result<(), PackError> {
        writer.push_blob(&self.bytes, &self.pages)
    }
}

/// Failure to validate cooked scene metadata or its page identity.
#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    /// Invalid framing, fields or references.
    Invalid(&'static str),
    /// Unsupported typed payload version.
    Version(u16),
    /// A configured or representable bound was exceeded.
    Limit(&'static str),
    /// Fallible allocation failed within configured limits.
    Allocation,
    /// Missing or incompatible R6 page metadata.
    Directory(Key),
    /// Invalid directory or sampling contract for the named texture variant.
    Variant(TextureVariantKey, VariantError),
    /// Invalid decoded geometry.
    Mesh(MeshError),
    /// R6 pack failed to read or authenticate a page.
    Pack(PackError),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(field) => write!(f, "invalid cooked asset {field}"),
            Self::Version(version) => write!(f, "unsupported cooked asset version {version}"),
            Self::Limit(field) => write!(f, "cooked asset exceeds {field} limit"),
            Self::Allocation => f.write_str("could not allocate cooked asset data"),
            Self::Directory(key) => write!(f, "cooked asset disagrees with pack entry {key:?}"),
            Self::Variant(key, error) => write!(f, "cooked texture variant {key:?}: {error}"),
            Self::Mesh(error) => write!(f, "invalid cooked mesh: {error}"),
            Self::Pack(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Variant(_, error) => Some(error),
            Self::Mesh(error) => Some(error),
            Self::Pack(error) => Some(error),
            _ => None,
        }
    }
}

impl From<MeshError> for Error {
    fn from(error: MeshError) -> Self {
        Self::Mesh(error)
    }
}

impl From<PackError> for Error {
    fn from(error: PackError) -> Self {
        Self::Pack(error)
    }
}

fn check_entry(
    entry: &Entry,
    key: Key,
    min: u64,
    max: u64,
    exact: Option<u64>,
) -> Result<(), Error> {
    if entry.stored > max {
        return Err(Error::Limit("page bytes"));
    }
    if entry.key != key
        || entry.payload != TYPED_PAYLOAD
        || entry.stored != entry.decoded
        || entry.stored < min
        || exact.is_some_and(|exact| entry.stored != exact)
        || entry.offset.checked_add(entry.stored).is_none()
    {
        return Err(Error::Directory(key));
    }
    Ok(())
}

fn read_page(pack: &Pack, entry: &Entry) -> Result<Vec<u8>, Error> {
    let size = usize::try_from(entry.stored).map_err(|_| Error::Limit("addressable page bytes"))?;
    let mut bytes = wire::reserve(size)?;
    bytes.resize(size, 0);
    pack.read_into(entry.key, &mut bytes)?;
    Ok(bytes)
}

fn check_lease(
    source: SourceId,
    key: Key,
    lease: &PageLease,
    mut lookup: impl FnMut(ResourceKey) -> Option<Entry>,
) -> Result<Entry, Error> {
    let address = ResourceKey { source, key };
    let entry = lease.entry();
    if lease.key() != address
        || lookup(address) != Some(entry)
        || lease.bytes().len() as u64 != entry.stored
    {
        return Err(Error::Directory(key));
    }
    Ok(entry)
}
