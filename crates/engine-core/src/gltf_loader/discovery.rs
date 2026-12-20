use std::borrow::Cow;
use std::fmt;
use std::ops::Range;

use crate::asset::{AssetError, MaterialDesc, ModelData};

use super::admission::{ParsedDocument, parse_offline_document, scene_instances};
use super::buffers::validate_ranges;
use super::images::material_factors;
use super::offline_image::{
    GltfDecodedImage, GltfImageInfo, decode_gltf_image, inspect_gltf_image,
};
use super::offline_source::{
    GltfExternalKind, GltfExternalRequest, decode_embedded, embedded_payload, external_path,
    geometry_buffers, load_offline_buffers, resolve_external,
};
use super::{GltfLimits, GltfLoader, GltfResourceLimits, convert_instances};

pub use gltf::texture::{
    MagFilter as GltfMagFilter, MinFilter as GltfMinFilter, WrappingMode as GltfWrapMode,
};

/// Bounds applied during offline texture discovery.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct GltfDiscoveryLimits {
    /// Main input, JSON document and resolved buffer bounds. Image fields bound the
    /// dimensions, aggregate upper bound on native pixel bytes, and estimated
    /// peak transient payload allowed for later decode.
    pub resources: GltfResourceLimits,
    /// Aggregate encoded bytes of referenced images, counted once per image
    /// index. An image in a buffer view must also fit the buffer bound.
    pub max_encoded_image_bytes: u64,
    /// Aggregate number of material-to-texture bindings.
    pub max_texture_uses: usize,
}

impl Default for GltfDiscoveryLimits {
    fn default() -> Self {
        Self {
            resources: GltfResourceLimits {
                max_input_bytes: 256 << 20,
                max_document_bytes: None,
                max_buffer_bytes: 512 << 20,
                max_image_width: 16_384,
                max_image_height: 16_384,
                max_image_bytes: 1 << 30,
                max_image_transient_bytes: 512 << 20,
            },
            max_encoded_image_bytes: 512 << 20,
            max_texture_uses: 65_536,
        }
    }
}

/// Core glTF texture semantics. The same image can have different roles in
/// separate bindings, including roles that require different transfer curves.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GltfTextureRole {
    /// sRGB colour and linear, straight alpha, modulated by base colour factor.
    BaseColor,
    /// Linear green roughness and blue metallic, modulated by their factors.
    MetallicRoughness,
    /// Linear tangent-space XYZ, with material normal scale applied to XY.
    Normal,
    /// Linear red occlusion, modulated by occlusion strength.
    Occlusion,
    /// sRGB RGB emission, modulated by the linear emissive factor.
    Emissive,
}

impl GltfTextureRole {
    /// Whether glTF specifies an sRGB transfer curve for the colour channels.
    pub const fn is_srgb(self) -> bool {
        matches!(self, Self::BaseColor | Self::Emissive)
    }
}

/// Original glTF sampler settings, preserving absent filter preferences.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GltfSampler {
    /// Source sampler index, or `None` for the implicit default sampler.
    pub index: Option<usize>,
    /// Magnification filter if specified.
    pub mag_filter: Option<GltfMagFilter>,
    /// Minification filter including the mip selection mode if specified.
    pub min_filter: Option<GltfMinFilter>,
    /// Horizontal wrap mode.
    pub wrap_s: GltfWrapMode,
    /// Vertical wrap mode.
    pub wrap_t: GltfWrapMode,
}

/// A texture as used by one glTF material.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GltfTextureUse {
    /// Material slot and channel interpretation.
    pub role: GltfTextureRole,
    /// Source glTF texture index.
    pub texture_index: usize,
    /// Source glTF image index.
    pub image_index: usize,
    /// Source texture coordinate set. The engine geometry path supports zero.
    pub tex_coord: u32,
    /// Original filter and wrap metadata.
    pub sampler: GltfSampler,
}

/// One source or implicit material with factors and its texture bindings.
#[derive(Clone, Debug, PartialEq)]
pub struct GltfDiscoveredMaterial {
    /// Original material index, or `None` for the implicit glTF material.
    pub source_index: Option<usize>,
    /// Scalar/vector factors and alpha settings. Bindings are in `textures`.
    pub material: MaterialDesc,
    /// All core PBR texture bindings, including emissive.
    pub textures: Vec<GltfTextureUse>,
}

/// Original location of the encoded image payload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GltfImageSource {
    /// A checked range inside the resolved source buffer.
    BufferView {
        /// Source glTF buffer index.
        buffer: usize,
        /// Byte offset within the buffer.
        offset: usize,
        /// Encoded payload length.
        length: usize,
    },
    /// A self-contained base64 image URI in the document.
    DataUri,
    /// A caller-resolved external file.
    External {
        /// Validated, once-decoded relative path originally passed to the resolver.
        path: String,
    },
}

/// Metadata for a referenced source image. Obtain the original encoded
/// payload with [`GltfDiscovery::image_bytes`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GltfSourceImage {
    /// Optional name from the document.
    pub name: Option<String>,
    /// Where the image was originally stored.
    pub source: GltfImageSource,
    /// Checked header metadata.
    pub info: GltfImageInfo,
    /// Number of encoded bytes available from discovery.
    pub encoded_len: usize,
}

enum ImagePayload {
    View { buffer: usize, bytes: Range<usize> },
    Owned(Vec<u8>),
}

impl ImagePayload {
    fn bytes<'a>(&'a self, buffers: &'a [Cow<'_, [u8]>]) -> &'a [u8] {
        match self {
            Self::View { buffer, bytes } => &buffers[*buffer][bytes.clone()],
            Self::Owned(bytes) => bytes,
        }
    }
}

/// Offline source graph and retained original encodings. GLB image ranges
/// can borrow the input bytes. This structure contains no decoded image data.
pub struct GltfDiscovery<'a> {
    /// Materials in original document order, followed by the implicit glTF
    /// material. Geometry material indices use this same ordering.
    pub materials: Vec<GltfDiscoveredMaterial>,
    /// Image metadata in original document order. Unreferenced entries are empty.
    pub images: Vec<Option<GltfSourceImage>>,
    document: gltf::Document,
    document_charge: Option<u64>,
    buffers: Vec<Cow<'a, [u8]>>,
    payloads: Vec<Option<ImagePayload>>,
}

impl fmt::Debug for GltfDiscovery<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GltfDiscovery")
            .field("materials", &self.materials)
            .field("images", &self.images)
            .finish_non_exhaustive()
    }
}

impl GltfDiscovery<'_> {
    /// Conservative byte charge admitted for JSON document storage and parser
    /// scratch. Returns `None` when document admission is disabled. The value
    /// excludes the input slice, decoded resources and post-parse work.
    #[must_use]
    pub fn document_charge_bytes(&self) -> Option<u64> {
        self.document_charge
    }

    /// Views the original encoded bytes at a source image index. Returns
    /// `None` for unreferenced and out-of-range images.
    pub fn image_bytes(&self, index: usize) -> Option<&[u8]> {
        Some(self.payloads.get(index)?.as_ref()?.bytes(&self.buffers))
    }

    /// Decodes one referenced image, retaining its original sample precision.
    ///
    /// # Errors
    ///
    /// Returns an error for a nonexistent or unreferenced image, a limit
    /// violation, or corrupt encoded pixels.
    pub fn decode_image(
        &self,
        index: usize,
        limits: &GltfResourceLimits,
    ) -> Result<GltfDecodedImage, AssetError> {
        let bytes = self.image_bytes(index).ok_or_else(|| {
            AssetError::Parse(format!("glTF image {index} is missing or unreferenced"))
        })?;
        decode_gltf_image(bytes, limits)
    }

    /// Checks that immutable triangle-list compilation can preserve the source geometry.
    ///
    /// The ordinary glTF loader can intentionally convert or discard unsupported
    /// source data. Paged importers call this check before converting geometry.
    ///
    /// # Errors
    ///
    /// Returns an unsupported source error for deformation, unsupported attributes
    /// or layouts that would change the source topology or logical index records.
    pub fn validate_static_geometry(&self) -> Result<(), AssetError> {
        use gltf::{Semantic, accessor::DataType, mesh::Mode};

        if self.document.animations().next().is_some() {
            return Err(AssetError::Unsupported("animated glTF geometry".into()));
        }
        if self.document.skins().next().is_some() {
            return Err(AssetError::Unsupported("skinned glTF geometry".into()));
        }
        for mesh in self.document.meshes() {
            for primitive in mesh.primitives() {
                let unsupported = |reason| {
                    AssetError::Unsupported(format!(
                        "mesh {} primitive {}: {reason}",
                        mesh.index(),
                        primitive.index()
                    ))
                };
                if primitive.mode() != Mode::Triangles {
                    return Err(unsupported("paged geometry requires triangle lists"));
                }
                if primitive.morph_targets().next().is_some() {
                    return Err(unsupported("paged geometry does not support morph targets"));
                }
                if primitive.attributes().any(|(attribute, _)| {
                    !matches!(
                        attribute,
                        Semantic::Positions
                            | Semantic::Normals
                            | Semantic::Tangents
                            | Semantic::TexCoords(0)
                            | Semantic::Colors(0)
                    )
                }) {
                    return Err(unsupported("vertex attribute excluded by the paged layout"));
                }
                let indices = primitive.indices();
                if indices.as_ref().is_some_and(|indices| {
                    !matches!(indices.data_type(), DataType::U16 | DataType::U32)
                }) {
                    return Err(unsupported(
                        "paged geometry requires 16-bit or 32-bit indices",
                    ));
                }
                if primitive.get(&Semantic::Normals).is_none()
                    && (indices.is_some() || primitive.get(&Semantic::Tangents).is_some())
                {
                    return Err(unsupported(
                        "paged geometry needs authored normals to preserve indices and tangents",
                    ));
                }
            }
        }
        Ok(())
    }

    /// Converts admitted geometry, without decoding any source image.
    /// The returned model has scalar material properties and an empty image
    /// list. Each primitive's material index addresses the discovery list.
    ///
    /// # Errors
    ///
    /// Returns an error for malformed geometry or a geometry limit violation.
    pub fn load_geometry(&self, limits: &GltfLimits) -> Result<ModelData, AssetError> {
        geometry_only(&self.document, &self.buffers, limits)
    }
}

impl GltfLoader {
    /// Discovers core PBR semantics and inspects referenced encoded images for
    /// offline compilation. Only this operation and geometry-only loading can
    /// resolve external resources, using the supplied callback. The callback
    /// must enforce the request's byte bound while reading and use the
    /// validated relative path literally within its chosen asset root.
    ///
    /// # Errors
    ///
    /// Returns an error for unsupported material semantics or encodings,
    /// malformed input, a resolver error or a configured limit violation.
    pub fn discover<'a>(
        &self,
        bytes: &'a [u8],
        limits: &GltfDiscoveryLimits,
        mut resolve: impl FnMut(GltfExternalRequest<'_>) -> Result<Vec<u8>, AssetError>,
    ) -> Result<GltfDiscovery<'a>, AssetError> {
        let ParsedDocument {
            document,
            blob,
            document_charge,
        } = parse_offline_document(bytes, &limits.resources)?;
        validate_ranges(&document)?;
        let materials = material_uses(&document, limits.max_texture_uses)?;
        let mut needed_images = vec![false; document.images().len()];
        for binding in materials.iter().flat_map(|m| &m.textures) {
            needed_images[binding.image_index] = true;
        }
        let mut needed_buffers = geometry_buffers(&document);
        for image in document
            .images()
            .filter(|image| needed_images[image.index()])
        {
            if let gltf::image::Source::View { view, .. } = image.source() {
                needed_buffers[view.buffer().index()] = true;
            }
        }
        let buffers = load_offline_buffers(
            &document,
            blob,
            &needed_buffers,
            limits.resources.max_buffer_bytes,
            &mut resolve,
        )?;

        let mut budget = SourceBudget {
            encoded_remaining: limits.max_encoded_image_bytes,
            native_remaining: limits.resources.max_image_bytes,
        };
        let mut images = Vec::with_capacity(needed_images.len());
        let mut payloads = Vec::with_capacity(needed_images.len());
        for image in document.images() {
            let (metadata, payload) = if needed_images[image.index()] {
                let (metadata, payload) =
                    read_image(&image, &buffers, limits, &mut budget, &mut resolve)?;
                (Some(metadata), Some(payload))
            } else {
                (None, None)
            };
            images.push(metadata);
            payloads.push(payload);
        }
        Ok(GltfDiscovery {
            materials,
            images,
            document,
            document_charge,
            buffers,
            payloads,
        })
    }

    /// Loads checked, image-free geometry without resolving an image URI or
    /// inspecting any image payload. The same material mapping as discovery
    /// applies. The source file itself can contain encoded images, for example
    /// in a shared buffer or inline URL. Runtime apps can use the separately
    /// cooked geometry artifact to avoid opening that file.
    ///
    /// # Errors
    ///
    /// Returns an error for malformed input, unsupported semantics, a buffer
    /// resolver error or a configured resource or geometry limit violation.
    pub fn load_geometry_only(
        &self,
        bytes: &[u8],
        limits: &GltfLimits,
        resources: &GltfResourceLimits,
        mut resolve: impl FnMut(GltfExternalRequest<'_>) -> Result<Vec<u8>, AssetError>,
    ) -> Result<ModelData, AssetError> {
        let ParsedDocument { document, blob, .. } = parse_offline_document(bytes, resources)?;
        validate_ranges(&document)?;
        let buffers = load_offline_buffers(
            &document,
            blob,
            &geometry_buffers(&document),
            resources.max_buffer_bytes,
            &mut resolve,
        )?;
        geometry_only(&document, &buffers, limits)
    }
}

fn geometry_only(
    document: &gltf::Document,
    buffers: &[Cow<'_, [u8]>],
    limits: &GltfLimits,
) -> Result<ModelData, AssetError> {
    let instances = scene_instances(document, buffers, limits)?;
    let mut primitives = convert_instances(&instances, buffers)?;
    let implicit = document.materials().len();
    for primitive in &mut primitives {
        primitive.material = Some(primitive.material.unwrap_or(implicit));
    }
    let model = ModelData {
        primitives,
        materials: document
            .materials()
            .map(|material| material_factors(&material))
            .chain(std::iter::once(implicit_material()))
            .collect(),
        images: Vec::new(),
    };
    model.validate()?;
    Ok(model)
}

fn implicit_material() -> MaterialDesc {
    MaterialDesc {
        metallic: 1.0,
        ..MaterialDesc::default()
    }
}

fn material_uses(
    document: &gltf::Document,
    max_uses: usize,
) -> Result<Vec<GltfDiscoveredMaterial>, AssetError> {
    use GltfTextureRole as Role;

    let mut remaining = max_uses;
    let mut materials = Vec::with_capacity(document.materials().len() + 1);
    for material in document.materials() {
        let pbr = material.pbr_metallic_roughness();
        let slots = [
            (
                Role::BaseColor,
                pbr.base_color_texture()
                    .map(|t| (t.texture(), t.tex_coord())),
            ),
            (
                Role::MetallicRoughness,
                pbr.metallic_roughness_texture()
                    .map(|t| (t.texture(), t.tex_coord())),
            ),
            (
                Role::Normal,
                material
                    .normal_texture()
                    .map(|t| (t.texture(), t.tex_coord())),
            ),
            (
                Role::Occlusion,
                material
                    .occlusion_texture()
                    .map(|t| (t.texture(), t.tex_coord())),
            ),
            (
                Role::Emissive,
                material
                    .emissive_texture()
                    .map(|t| (t.texture(), t.tex_coord())),
            ),
        ];
        let mut textures = Vec::new();
        for (role, slot) in slots {
            let Some((texture, tex_coord)) = slot else {
                continue;
            };
            remaining = remaining.checked_sub(1).ok_or_else(|| {
                AssetError::Unsupported(format!(
                    "glTF exceeds the limit of {max_uses} texture uses"
                ))
            })?;
            let sampler = texture.sampler();
            textures.push(GltfTextureUse {
                role,
                texture_index: texture.index(),
                image_index: texture.source().index(),
                tex_coord,
                sampler: GltfSampler {
                    index: sampler.index(),
                    mag_filter: sampler.mag_filter(),
                    min_filter: sampler.min_filter(),
                    wrap_s: sampler.wrap_s(),
                    wrap_t: sampler.wrap_t(),
                },
            });
        }
        materials.push(GltfDiscoveredMaterial {
            source_index: material.index(),
            material: material_factors(&material),
            textures,
        });
    }
    materials.push(GltfDiscoveredMaterial {
        source_index: None,
        material: implicit_material(),
        textures: Vec::new(),
    });
    Ok(materials)
}

struct SourceBudget {
    encoded_remaining: u64,
    native_remaining: u64,
}

fn read_image(
    image: &gltf::Image<'_>,
    buffers: &[Cow<'_, [u8]>],
    limits: &GltfDiscoveryLimits,
    budget: &mut SourceBudget,
    resolve: &mut impl FnMut(GltfExternalRequest<'_>) -> Result<Vec<u8>, AssetError>,
) -> Result<(GltfSourceImage, ImagePayload), AssetError> {
    use gltf::image::Source;

    let max_encoded = budget
        .encoded_remaining
        .min(limits.resources.max_image_transient_bytes);
    let encoded_limit_error = || {
        AssetError::Unsupported(format!(
            "encoded glTF image {} exceeds its remaining byte budget",
            image.index()
        ))
    };
    let check_encoded = |len: usize| {
        if len as u64 > max_encoded {
            Err(encoded_limit_error())
        } else {
            Ok(())
        }
    };
    let (source, payload, mime, additional_mime) = match image.source() {
        Source::View { view, mime_type } => {
            let buffer = view.buffer().index();
            let offset = view.offset();
            let length = view.length();
            check_encoded(length)?;
            (
                GltfImageSource::BufferView {
                    buffer,
                    offset,
                    length,
                },
                ImagePayload::View {
                    buffer,
                    bytes: offset..offset + length,
                },
                Some(mime_type),
                None,
            )
        }
        Source::Uri { uri, mime_type } if uri.starts_with("data:") => {
            let (mime, len) = embedded_payload(uri)?;
            check_encoded(len)?;
            (
                GltfImageSource::DataUri,
                ImagePayload::Owned(decode_embedded(uri, len)?),
                Some(mime),
                mime_type,
            )
        }
        Source::Uri { uri, mime_type } => {
            let path = external_path(uri)?;
            let bytes = resolve_external(GltfExternalKind::Image, &path, max_encoded, resolve)?;
            (
                GltfImageSource::External { path },
                ImagePayload::Owned(bytes),
                mime_type,
                None,
            )
        }
    };
    let bytes = payload.bytes(buffers);
    let mut resources = limits.resources;
    resources.max_image_bytes = budget.native_remaining;
    let (info, native) = inspect_gltf_image(bytes, &resources)?;
    for declared in [mime, additional_mime].into_iter().flatten() {
        if declared != info.mime_type.as_str() {
            return Err(AssetError::Unsupported(format!(
                "glTF image {} declares MIME {declared:?}, payload is {}",
                image.index(),
                info.mime_type.as_str()
            )));
        }
    }
    budget.encoded_remaining -= bytes.len() as u64;
    budget.native_remaining -= native;
    Ok((
        GltfSourceImage {
            name: image.name().map(str::to_owned),
            source,
            info,
            encoded_len: bytes.len(),
        },
        payload,
    ))
}

pub(super) fn validate_offline_semantics(
    root: &gltf::json::Root,
    bounded: bool,
) -> Result<(), AssetError> {
    use gltf::json::{mesh::Semantic, validation::Checked};

    if root.asset.version != "2.0"
        || root
            .asset
            .min_version
            .as_deref()
            .is_some_and(|version| version != "2.0")
    {
        return Err(AssetError::Unsupported(
            "offline compilation requires glTF 2.0".into(),
        ));
    }
    if let Some(extension) = root
        .extensions_required
        .first()
        .or(root.extensions_used.first())
    {
        let preview = bounded.then(|| extension.char_indices().nth(128)).flatten();
        let message = match preview {
            Some((end, _)) => format!("glTF extension {:?}…", &extension[..end]),
            None => format!("glTF extension {extension:?}"),
        };
        return Err(AssetError::Unsupported(message));
    }
    // Even an undeclared extension in source data must not silently select
    // another image or change a texture's interpretation.
    if root.extensions.is_some()
        || root.textures.iter().any(|item| item.extensions.is_some())
        || root.samplers.iter().any(|item| item.extensions.is_some())
        || root.images.iter().any(|item| item.extensions.is_some())
        || root
            .buffer_views
            .iter()
            .any(|item| item.extensions.is_some())
        || root.meshes.iter().any(|mesh| {
            mesh.extensions.is_some()
                || mesh.primitives.iter().any(|item| item.extensions.is_some())
        })
        || root.nodes.iter().any(|item| item.extensions.is_some())
    {
        return Err(AssetError::Unsupported(
            "glTF source contains an undeclared asset extension".into(),
        ));
    }

    for (index, image) in root.images.iter().enumerate() {
        let valid_source = match (&image.uri, image.buffer_view, &image.mime_type) {
            (Some(uri), None, _) => !uri.is_empty(),
            (None, Some(_), Some(mime)) => !mime.0.is_empty(),
            _ => false,
        };
        if !valid_source {
            return Err(AssetError::Parse(format!(
                "glTF image {index} requires either a URI or a buffer view with MIME type"
            )));
        }
    }

    let mut textured = Vec::with_capacity(root.materials.len());
    for (index, material) in root.materials.iter().enumerate() {
        textured.push(validate_texture_slots(index, material)?);
    }
    let positions = Checked::Valid(Semantic::Positions);
    let uv0 = Checked::Valid(Semantic::TexCoords(0));
    for (mesh_index, mesh) in root.meshes.iter().enumerate() {
        for (primitive_index, primitive) in mesh.primitives.iter().enumerate() {
            let needs_uv = primitive
                .material
                .and_then(|index| textured.get(index.value()))
                .copied()
                .unwrap_or(false);
            if needs_uv
                && primitive.attributes.contains_key(&positions)
                && !primitive.attributes.contains_key(&uv0)
            {
                return Err(AssetError::Parse(format!(
                    "glTF mesh {mesh_index} primitive {primitive_index} has textured material but no TEXCOORD_0"
                )));
            }
        }
    }
    Ok(())
}

fn validate_texture_slots(
    index: usize,
    material: &gltf::json::Material,
) -> Result<bool, AssetError> {
    let pbr = &material.pbr_metallic_roughness;
    if material.extensions.is_some() || pbr.extensions.is_some() {
        return Err(AssetError::Unsupported(format!(
            "glTF material {index} uses an extension"
        )));
    }
    let info =
        |texture: &gltf::json::texture::Info| (texture.tex_coord, texture.extensions.is_some());
    let slots = [
        pbr.base_color_texture.as_ref().map(info),
        pbr.metallic_roughness_texture.as_ref().map(info),
        material
            .normal_texture
            .as_ref()
            .map(|t| (t.tex_coord, t.extensions.is_some())),
        material
            .occlusion_texture
            .as_ref()
            .map(|t| (t.tex_coord, t.extensions.is_some())),
        material.emissive_texture.as_ref().map(info),
    ];
    for (set, extension) in slots.into_iter().flatten() {
        if extension || set != 0 {
            let reason = if extension {
                "an unsupported texture transform or binding extension".into()
            } else {
                format!("unsupported TEXCOORD_{set}")
            };
            return Err(AssetError::Unsupported(format!(
                "glTF material {index} uses {reason}"
            )));
        }
    }

    let scalar_factors = [pbr.metallic_factor.0, pbr.roughness_factor.0];
    let occlusion = material.occlusion_texture.as_ref().map(|t| t.strength.0);
    let invalid_factor = pbr
        .base_color_factor
        .0
        .into_iter()
        .chain(material.emissive_factor.0)
        .chain(scalar_factors)
        .chain(occlusion)
        .any(|factor| !(0.0..=1.0).contains(&factor));
    if invalid_factor
        || material
            .normal_texture
            .as_ref()
            .is_some_and(|texture| !texture.scale.is_finite())
        || material
            .alpha_cutoff
            .is_some_and(|cutoff| !cutoff.0.is_finite() || cutoff.0 < 0.0)
    {
        return Err(AssetError::Parse(format!(
            "glTF material {index} has an invalid factor"
        )));
    }
    Ok(slots.into_iter().any(|slot| slot.is_some()))
}
