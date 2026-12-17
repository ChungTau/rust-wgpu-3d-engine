//! A [`ModelLoader`] for glTF 2.0 (enabled by the `gltf` cargo feature).
//!
//! [`GltfLoader`] loads **static geometry** from binary glTF (`.glb`) and
//! from self-contained `.gltf` JSON whose buffers and images are embedded as
//! `data:` URIs:
//!
//! * per primitive: `POSITION`, `NORMAL`, `TEXCOORD_0`, `COLOR_0` and
//!   indices, converted to the [standard vertex layout](crate::VertexLayout::standard)
//!   with [`MeshBuilder::build_standard`] (missing normals are computed);
//! * node transforms of the default scene (or the first scene), flattened
//!   into each [`ModelPrimitive::transform`];
//! * per primitive also `TANGENT`; when the primitive's material has a
//!   normal texture and the file has no tangents, they are computed
//!   ([`MeshData::compute_tangents`](crate::MeshData::compute_tangents));
//! * materials (metallic-roughness): base colour factor and texture
//!   (decoded to `Rgba8UnormSrgb`), metallic and roughness factors and
//!   texture, normal texture and scale, occlusion texture and strength
//!   (decoded to `Rgba8Unorm`), emissive factor, `doubleSided` and alpha
//!   mode;
//! * topologies: points, lines, line strips, triangles and triangle strips
//!   map directly; line loops become line strips and triangle fans become
//!   triangle lists.
//!
//! Deliberately **ignored**: skins, joints and weights, animations, morph
//! targets, cameras, lights, texture coordinate sets other than 0, texture
//! samplers and transforms, the emissive texture, material extensions and
//! all other material properties. The engine is
//! rendering-only and has no animation system by design.
//!
//! External resources (URIs that are not `data:` URIs) are rejected with
//! [`AssetError::ExternalReference`]: the loader works on a byte slice and
//! never touches the file system.
//!
//! # Untrusted input
//!
//! A file that breaks the glTF rules the loader relies on is an error, never a
//! panic:
//!
//! * every accessor the loader reads (`POSITION`, `NORMAL`, `TANGENT`,
//!   `TEXCOORD_0`, `COLOR_0` and indices) must have the type and component
//!   type the specification allows for its use, at least one element, a
//!   buffer view stride no smaller than one element and a sparse count from 1
//!   to its own count ([`AssetError::Parse`]);
//! * every node of the scene must be reached exactly once: a node listed twice
//!   in its scene, a node with several parents and a cycle are
//!   [`AssetError::Parse`], and so is a file without a scene whose nodes form
//!   a cycle with no root;
//! * the decoded geometry is bounded by [`GltfLimits`], checked from the
//!   accessor counts before any vertex is decoded
//!   ([`AssetError::Unsupported`]). [`ModelLoader::load`] uses
//!   [`GltfLimits::DEFAULT`]; [`GltfLoader::load_with_limits`] takes others.
//!   Each mesh primitive is converted and counted toward the byte limit once.
//!   Each node that draws it contributes one instance to the primitive limit.
//!   Images are not counted: they are decoded before their size is known.

use std::collections::hash_map::Entry;
use std::collections::HashMap;
use std::sync::Arc;

use glam::Mat4;
use gltf::mesh::Mode;

use crate::asset::{AlphaMode, AssetError, MaterialDesc, ModelData, ModelLoader, ModelPrimitive};
use crate::color::{linear_to_srgb, unorm_to_u8, Color};
use crate::image::{ImageData, PixelFormat};
use crate::mesh::{
    Indices, MeshBuilder, MeshData, PrimitiveTopology, VertexLayout, VertexSemantic,
};

/// Loads static glTF 2.0 models (`.glb` and embedded `.gltf`). See the
/// [module docs](self) for what is and is not imported.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GltfLoader;

impl GltfLoader {
    /// Creates a loader.
    #[inline]
    pub const fn new() -> Self {
        Self
    }

    /// Loads a model like [`ModelLoader::load`], with `limits` in place of
    /// [`GltfLimits::DEFAULT`].
    ///
    /// # Errors
    ///
    /// [`AssetError::Unsupported`] when the decoded geometry would exceed
    /// `limits` (nothing of it is decoded then), and every error of
    /// [`ModelLoader::load`].
    pub fn load_with_limits(
        &self,
        bytes: &[u8],
        limits: &GltfLimits,
    ) -> Result<ModelData, AssetError> {
        let gltf::Gltf { document, blob } =
            gltf::Gltf::from_slice(bytes).map_err(|e| AssetError::Parse(e.to_string()))?;
        let buffers = load_buffers(&document, blob)?;
        validate_ranges(&document, &buffers)?;
        // Structure, accessor semantics and limits are checked before
        // anything is decoded.
        let instances = scene_instances(&document, limits)?;
        let (images, image_remap) = load_images(&document, &buffers)?;
        let materials = document
            .materials()
            .map(|m| convert_material(&m, &image_remap))
            .collect();
        let primitives = convert_instances(&instances, &buffers)?;
        let model = ModelData {
            primitives,
            materials,
            images,
        };
        model.validate()?;
        Ok(model)
    }
}

impl ModelLoader for GltfLoader {
    fn load(&self, bytes: &[u8]) -> Result<ModelData, AssetError> {
        self.load_with_limits(bytes, &GltfLimits::DEFAULT)
    }

    fn extensions(&self) -> &[&str] {
        &["glb", "gltf"]
    }
}

/// Bounds on what one glTF load may decode
/// ([`GltfLoader::load_with_limits`]).
///
/// Exceeding a bound is [`AssetError::Unsupported`]. The check runs on the
/// accessor counts before any geometry is decoded.
///
/// ```
/// use engine_core::GltfLimits;
///
/// let limits = GltfLimits::DEFAULT.with_max_mesh_bytes(64 << 20);
/// assert_eq!(limits.max_primitives, GltfLimits::DEFAULT.max_primitives);
/// assert_eq!(GltfLimits::default(), GltfLimits::DEFAULT);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct GltfLimits {
    /// Most bytes of decoded geometry: vertices and indices of every
    /// distinct mesh primitive, counted once regardless of how many nodes
    /// draw it. The accessor counts give an upper bound: the standard
    /// vertex stride (plus a tangent where the file has one or the material
    /// has a normal texture) per vertex and 4 bytes per index after the
    /// topology conversion.
    pub max_mesh_bytes: u64,
    /// Most drawable primitive instances in the result, counted per node.
    pub max_primitives: usize,
}

impl GltfLimits {
    /// 512 MiB of geometry and 65,536 primitives.
    pub const DEFAULT: Self = Self {
        max_mesh_bytes: 512 << 20,
        max_primitives: 65_536,
    };

    /// No bound.
    pub const UNLIMITED: Self = Self {
        max_mesh_bytes: u64::MAX,
        max_primitives: usize::MAX,
    };

    /// A copy with [`max_mesh_bytes`](Self::max_mesh_bytes) set to `bytes`.
    #[inline]
    #[must_use]
    pub const fn with_max_mesh_bytes(mut self, bytes: u64) -> Self {
        self.max_mesh_bytes = bytes;
        self
    }

    /// A copy with [`max_primitives`](Self::max_primitives) set to `count`.
    #[inline]
    #[must_use]
    pub const fn with_max_primitives(mut self, count: usize) -> Self {
        self.max_primitives = count;
        self
    }
}

impl Default for GltfLimits {
    /// [`GltfLimits::DEFAULT`].
    #[inline]
    fn default() -> Self {
        Self::DEFAULT
    }
}

fn is_data_uri(uri: &str) -> bool {
    uri.starts_with("data:")
}

/// Resolves every buffer from the GLB `BIN` chunk or an embedded data URI.
fn load_buffers(
    document: &gltf::Document,
    mut blob: Option<Vec<u8>>,
) -> Result<Vec<gltf::buffer::Data>, AssetError> {
    let mut buffers = Vec::with_capacity(document.buffers().len());
    for buffer in document.buffers() {
        let source = buffer.source();
        if let gltf::buffer::Source::Uri(uri) = source {
            if !is_data_uri(uri) {
                return Err(AssetError::ExternalReference(uri.to_owned()));
            }
        }
        // With no base path, only the BIN chunk and data URIs are resolved;
        // the file system is never accessed.
        let data = gltf::buffer::Data::from_source_and_blob(source, None, &mut blob)
            .map_err(|e| AssetError::Parse(format!("buffer {}: {e}", buffer.index())))?;
        if data.0.len() < buffer.length() {
            return Err(AssetError::Parse(format!(
                "buffer {} has {} bytes but declares {}",
                buffer.index(),
                data.0.len(),
                buffer.length()
            )));
        }
        buffers.push(data);
    }
    Ok(buffers)
}

/// Checks that every buffer view lies inside its buffer and every accessor
/// (and sparse index and value range) inside its view, before anything reads
/// them: the image decoder slices views without checking.
fn validate_ranges(
    document: &gltf::Document,
    buffers: &[gltf::buffer::Data],
) -> Result<(), AssetError> {
    for view in document.views() {
        let available = buffers.get(view.buffer().index()).map_or(0, |b| b.0.len());
        let end = view.offset().checked_add(view.length());
        if end.is_none_or(|end| end > available) {
            return Err(AssetError::Parse(format!(
                "buffer view {}: bytes {}..+{} are outside buffer {} of {available} bytes",
                view.index(),
                view.offset(),
                view.length(),
                view.buffer().index()
            )));
        }
    }
    for accessor in document.accessors() {
        let what = || format!("accessor {}", accessor.index());
        let size = accessor.size();
        if let Some(view) = accessor.view() {
            check_range(&view, accessor.offset(), accessor.count(), size, &what)?;
        }
        if let Some(sparse) = accessor.sparse() {
            let indices = sparse.indices();
            let index_size = indices.index_type().size();
            let what_indices = || format!("{} sparse indices", what());
            check_range(
                &indices.view(),
                indices.offset(),
                sparse.count(),
                index_size,
                &what_indices,
            )?;
            let values = sparse.values();
            let what_values = || format!("{} sparse values", what());
            check_range(
                &values.view(),
                values.offset(),
                sparse.count(),
                size,
                &what_values,
            )?;
        }
    }
    Ok(())
}

/// Checks that `count` elements of `size` bytes from `offset`, spaced by the
/// view's stride (or packed), end inside `view`.
fn check_range(
    view: &gltf::buffer::View<'_>,
    offset: usize,
    count: usize,
    size: usize,
    what: &dyn Fn() -> String,
) -> Result<(), AssetError> {
    let stride = view.stride().unwrap_or(size);
    let end = match count.checked_sub(1) {
        None => Some(offset),
        Some(last) => last
            .checked_mul(stride)
            .and_then(|start| start.checked_add(offset))
            .and_then(|start| start.checked_add(size)),
    };
    if end.is_none_or(|end| end > view.length()) {
        return Err(AssetError::Parse(format!(
            "{}: {count} elements of {size} bytes from byte {offset} (stride {stride}) do not fit in buffer view {} of {} bytes",
            what(),
            view.index(),
            view.length()
        )));
    }
    Ok(())
}

/// Where each glTF image ended up in [`ModelData::images`]: `[srgb, linear]`
/// (an image used both as colour and as data is decoded twice).
type ImageRemap = Vec<[Option<usize>; 2]>;

/// The textures of a material and whether each holds colour (sRGB).
fn material_textures<'a>(
    material: &gltf::Material<'a>,
) -> [(Option<gltf::texture::Texture<'a>>, bool); 4] {
    let pbr = material.pbr_metallic_roughness();
    [
        (pbr.base_color_texture().map(|i| i.texture()), true),
        (pbr.metallic_roughness_texture().map(|i| i.texture()), false),
        (material.normal_texture().map(|i| i.texture()), false),
        (material.occlusion_texture().map(|i| i.texture()), false),
    ]
}

/// Decodes the images used by materials: colour textures to
/// `Rgba8UnormSrgb`, data textures (metallic-roughness, normal, occlusion)
/// to `Rgba8Unorm`.
fn load_images(
    document: &gltf::Document,
    buffers: &[gltf::buffer::Data],
) -> Result<(Vec<ImageData>, ImageRemap), AssetError> {
    let mut remap = vec![[None; 2]; document.images().len()];
    let mut images = Vec::new();
    for material in document.materials() {
        for (texture, srgb) in material_textures(&material) {
            let Some(texture) = texture else {
                continue;
            };
            let image = texture.source();
            let Some(slot) = remap
                .get_mut(image.index())
                .map(|slots| &mut slots[usize::from(!srgb)])
            else {
                continue;
            };
            if slot.is_some() {
                continue;
            }
            let base = match image.source() {
                gltf::image::Source::View { .. } => None,
                gltf::image::Source::Uri { uri, .. } if is_data_uri(uri) => {
                    // A base path is required by the decoder for URI sources; a
                    // data URI is decoded in memory and never touches it.
                    Some(std::path::Path::new("."))
                }
                gltf::image::Source::Uri { uri, .. } => {
                    return Err(AssetError::ExternalReference(uri.to_owned()));
                }
            };
            let decoded = gltf::image::Data::from_source(image.source(), base, buffers)
                .map_err(|e| AssetError::Parse(format!("image {}: {e}", image.index())))?;
            *slot = Some(images.len());
            images.push(convert_image(decoded, srgb)?);
        }
    }
    Ok((images, remap))
}

/// Converts a decoded glTF image to `Rgba8UnormSrgb` (`srgb`, colour) or
/// `Rgba8Unorm` (data).
fn convert_image(data: gltf::image::Data, srgb: bool) -> Result<ImageData, AssetError> {
    use gltf::image::Format;

    #[derive(Clone, Copy)]
    enum Component {
        U8,
        U16,
        F32,
    }
    let (channels, component) = match data.format {
        Format::R8 => (1, Component::U8),
        Format::R8G8 => (2, Component::U8),
        Format::R8G8B8 => (3, Component::U8),
        Format::R8G8B8A8 => (4, Component::U8),
        Format::R16 => (1, Component::U16),
        Format::R16G16 => (2, Component::U16),
        Format::R16G16B16 => (3, Component::U16),
        Format::R16G16B16A16 => (4, Component::U16),
        Format::R32G32B32FLOAT => (3, Component::F32),
        Format::R32G32B32A32FLOAT => (4, Component::F32),
    };
    let component_size = match component {
        Component::U8 => 1,
        Component::U16 => 2,
        Component::F32 => 4,
    };
    let pixel_size = channels * component_size;
    let pixel_count = (data.width as usize).saturating_mul(data.height as usize);
    let expected = pixel_count.saturating_mul(pixel_size);
    if data.pixels.len() != expected {
        return Err(AssetError::Parse(format!(
            "decoded image has {} bytes, expected {expected}",
            data.pixels.len()
        )));
    }

    let mut pixels = Vec::with_capacity(pixel_count * 4);
    for px in data.pixels.chunks_exact(pixel_size) {
        // `is_color` selects sRGB encoding for float colour data; 8/16-bit
        // data is stored as it is meant to be read (sRGB-encoded colour in
        // PNG/JPEG, raw values for data textures).
        let read = |i: usize, is_color: bool| -> u8 {
            let is_color = is_color && srgb;
            let at = i * component_size;
            match component {
                Component::U8 => px[at],
                Component::U16 => (u16::from_ne_bytes([px[at], px[at + 1]]) >> 8) as u8,
                Component::F32 => {
                    let v = f32::from_ne_bytes([px[at], px[at + 1], px[at + 2], px[at + 3]]);
                    unorm_to_u8(if is_color { linear_to_srgb(v) } else { v })
                }
            }
        };
        let rgba = match channels {
            1 => {
                let l = read(0, true);
                [l, l, l, 255]
            }
            2 => {
                let l = read(0, true);
                [l, l, l, read(1, false)]
            }
            3 => [read(0, true), read(1, true), read(2, true), 255],
            _ => [read(0, true), read(1, true), read(2, true), read(3, false)],
        };
        pixels.extend_from_slice(&rgba);
    }
    let format = if srgb {
        PixelFormat::Rgba8UnormSrgb
    } else {
        PixelFormat::Rgba8Unorm
    };
    Ok(ImageData::new(data.width, data.height, format, pixels)?)
}

fn convert_material(material: &gltf::Material<'_>, image_remap: &ImageRemap) -> MaterialDesc {
    let pbr = material.pbr_metallic_roughness();
    let [base_color_texture, metallic_roughness_texture, normal_texture, occlusion_texture] =
        material_textures(material).map(|(texture, srgb)| {
            texture.and_then(|t| {
                image_remap
                    .get(t.source().index())
                    .and_then(|slots| slots[usize::from(!srgb)])
            })
        });
    let alpha_mode = match material.alpha_mode() {
        gltf::material::AlphaMode::Opaque => AlphaMode::Opaque,
        gltf::material::AlphaMode::Mask => AlphaMode::Mask(material.alpha_cutoff().unwrap_or(0.5)),
        gltf::material::AlphaMode::Blend => AlphaMode::Blend,
    };
    let [er, eg, eb] = material.emissive_factor();
    MaterialDesc {
        name: material.name().map(str::to_owned),
        // glTF base colour and emissive factors are linear.
        base_color: Color::from_array(pbr.base_color_factor()),
        base_color_texture,
        double_sided: material.double_sided(),
        alpha_mode,
        metallic: pbr.metallic_factor(),
        roughness: pbr.roughness_factor(),
        metallic_roughness_texture,
        normal_texture,
        normal_scale: material.normal_texture().map_or(1.0, |n| n.scale()),
        occlusion_texture,
        occlusion_strength: material.occlusion_texture().map_or(1.0, |o| o.strength()),
        emissive: Color::rgb(er, eg, eb),
    }
}

/// One node of the scene that draws a mesh, with its flattened world
/// transform.
type Instance<'a> = (gltf::Node<'a>, Mat4);

/// Walks the scene graph and returns, in draw order, every node that draws a
/// mesh with its world transform. Checks on the way, before anything is
/// decoded, that each node is reached exactly once, that every primitive
/// drawn has valid accessors ([`validate_primitive`]) and that the geometry
/// to decode stays within `limits`.
fn scene_instances<'a>(
    document: &'a gltf::Document,
    limits: &GltfLimits,
) -> Result<Vec<Instance<'a>>, AssetError> {
    let node_count = document.nodes().len();
    let scene = document
        .default_scene()
        .or_else(|| document.scenes().next());
    let roots: Vec<gltf::Node<'_>> = match &scene {
        Some(scene) => scene.nodes().collect(),
        None => {
            // No scene: treat every node without a parent as a root.
            let mut has_parent = vec![false; node_count];
            for node in document.nodes() {
                for child in node.children() {
                    if let Some(flag) = has_parent.get_mut(child.index()) {
                        *flag = true;
                    }
                }
            }
            document
                .nodes()
                .filter(|n| !has_parent.get(n.index()).copied().unwrap_or(false))
                .collect()
        }
    };

    let vertex_stride = u64::from(VertexLayout::standard().stride);
    let mut budget = GeometryBudget {
        limits,
        bytes: 0,
        primitives: 0,
    };
    let mut mesh_primitive_counts = HashMap::new();
    let mut visited = vec![false; node_count];
    let mut stack: Vec<Instance<'_>> = roots
        .into_iter()
        .rev()
        .map(|n| (n, Mat4::IDENTITY))
        .collect();
    let mut instances = Vec::new();
    while let Some((node, parent)) = stack.pop() {
        // In a valid glTF every node has at most one parent and a scene lists
        // each root once, so a traversal reaches each node at most once.
        let seen = visited
            .get_mut(node.index())
            .ok_or_else(|| AssetError::Parse(format!("node {} does not exist", node.index())))?;
        if std::mem::replace(seen, true) {
            return Err(AssetError::Parse(format!(
                "node {} is reached more than once: a cycle, a node with several parents, \
                 or a node listed twice in its scene",
                node.index()
            )));
        }
        let world = parent * Mat4::from_cols_array_2d(&node.transform().matrix());
        if let Some(mesh) = node.mesh() {
            match mesh_primitive_counts.entry(mesh.index()) {
                Entry::Occupied(entry) => budget.add(*entry.get(), 0)?,
                Entry::Vacant(entry) => {
                    let mut count = 0;
                    for primitive in mesh.primitives() {
                        validate_primitive(&primitive, mesh.index())?;
                        if let Some(bytes) = estimate_primitive_bytes(&primitive, vertex_stride) {
                            budget.add(1, bytes)?;
                            count += 1;
                        }
                    }
                    entry.insert(count);
                }
            }
            instances.push((node.clone(), world));
        }
        stack.extend(
            node.children()
                .map(|c| (c, world))
                .collect::<Vec<_>>()
                .into_iter()
                .rev(),
        );
    }
    if scene.is_none() && visited.iter().any(|&v| !v) {
        // Without a scene, a node that no root reaches lies on a cycle (or
        // under one).
        return Err(AssetError::Parse("nodes form a cycle with no root".into()));
    }
    Ok(instances)
}

/// The geometry admitted so far against [`GltfLimits`].
struct GeometryBudget<'l> {
    limits: &'l GltfLimits,
    bytes: u64,
    primitives: usize,
}

impl GeometryBudget<'_> {
    /// Admits drawable instances and any new geometry they need.
    fn add(&mut self, instances: usize, bytes: u64) -> Result<(), AssetError> {
        self.primitives = self.primitives.saturating_add(instances);
        if self.primitives > self.limits.max_primitives {
            return Err(AssetError::Unsupported(format!(
                "the model has more than {} primitives (GltfLimits::max_primitives)",
                self.limits.max_primitives
            )));
        }
        self.bytes = self.bytes.saturating_add(bytes);
        if self.bytes > self.limits.max_mesh_bytes {
            return Err(AssetError::Unsupported(format!(
                "decoded geometry exceeds the limit of {} bytes (GltfLimits::max_mesh_bytes)",
                self.limits.max_mesh_bytes
            )));
        }
        Ok(())
    }
}

/// An upper bound of the bytes [`convert_primitive`] produces for
/// `primitive`, from accessor counts only: `vertex_stride` (plus a tangent
/// where one is read or computed) per vertex and 4 bytes per index after the
/// topology conversion. `None` for a primitive without positions (it is not
/// converted).
fn estimate_primitive_bytes(primitive: &gltf::Primitive<'_>, vertex_stride: u64) -> Option<u64> {
    let vertices = primitive.get(&gltf::Semantic::Positions)?.count() as u64;
    let tangent = primitive.get(&gltf::Semantic::Tangents).is_some()
        || primitive.material().normal_texture().is_some();
    let stride = vertex_stride + if tangent { 16 } else { 0 };
    let sequence = primitive.indices().map_or(vertices, |i| i.count() as u64);
    let elements = match primitive.mode() {
        // A line loop is closed with one more index, a fan becomes a list of
        // `3 * (n - 2)`.
        Mode::LineLoop => sequence.saturating_add(1),
        Mode::TriangleFan => sequence.saturating_mul(3),
        _ => sequence,
    };
    Some(
        vertices
            .saturating_mul(stride)
            .saturating_add(elements.saturating_mul(4)),
    )
}

/// Checks the accessors of `primitive` that [`convert_primitive`] reads
/// against the uses the glTF specification allows, so the `gltf` reader never
/// sees a combination it asserts against or does not handle.
fn validate_primitive(primitive: &gltf::Primitive<'_>, mesh: usize) -> Result<(), AssetError> {
    use gltf::accessor::{DataType as T, Dimensions as D};
    use gltf::Semantic;

    let check = |name: &str,
                 accessor: &gltf::Accessor<'_>,
                 dimensions: &[D],
                 types: &[T]|
     -> Result<(), AssetError> {
        let fail = |what: String| {
            Err(AssetError::Parse(format!(
                "mesh {mesh} primitive {}: {name} accessor {}: {what}",
                primitive.index(),
                accessor.index()
            )))
        };
        if !dimensions.contains(&accessor.dimensions()) {
            return fail(format!(
                "type {:?} is not allowed (expected one of {dimensions:?})",
                accessor.dimensions()
            ));
        }
        if !types.contains(&accessor.data_type()) {
            return fail(format!(
                "component type {:?} is not allowed (expected one of {types:?})",
                accessor.data_type()
            ));
        }
        if accessor.count() == 0 {
            return fail("count is 0 (at least 1 is required)".into());
        }
        let size = accessor.size();
        let stride_ok = |view: &gltf::buffer::View<'_>, size: usize| {
            view.stride().is_none_or(|stride| stride >= size)
        };
        if let Some(view) = accessor.view() {
            if !stride_ok(&view, size) {
                return fail(format!(
                    "byte stride {} of buffer view {} is smaller than one element ({size} bytes)",
                    view.stride().unwrap_or(0),
                    view.index()
                ));
            }
        }
        if let Some(sparse) = accessor.sparse() {
            if sparse.count() == 0 || sparse.count() > accessor.count() {
                return fail(format!(
                    "sparse count {} is outside 1..={}",
                    sparse.count(),
                    accessor.count()
                ));
            }
            let indices = sparse.indices();
            let values = sparse.values();
            if !stride_ok(&indices.view(), indices.index_type().size())
                || !stride_ok(&values.view(), size)
            {
                return fail(
                    "a sparse buffer view has a byte stride smaller than one element".into(),
                );
            }
        }
        Ok(())
    };

    for (semantic, accessor) in primitive.attributes() {
        match semantic {
            Semantic::Positions => check("POSITION", &accessor, &[D::Vec3], &[T::F32])?,
            Semantic::Normals => check("NORMAL", &accessor, &[D::Vec3], &[T::F32])?,
            Semantic::Tangents => check("TANGENT", &accessor, &[D::Vec4], &[T::F32])?,
            Semantic::TexCoords(0) => check(
                "TEXCOORD_0",
                &accessor,
                &[D::Vec2],
                &[T::F32, T::U8, T::U16],
            )?,
            Semantic::Colors(0) => check(
                "COLOR_0",
                &accessor,
                &[D::Vec3, D::Vec4],
                &[T::F32, T::U8, T::U16],
            )?,
            // Not read.
            _ => {}
        }
    }
    if let Some(indices) = primitive.indices() {
        check("indices", &indices, &[D::Scalar], &[T::U8, T::U16, T::U32])?;
    }
    Ok(())
}

/// Converts each distinct primitive once and emits its instances in scene order.
fn convert_instances(
    instances: &[Instance<'_>],
    buffers: &[gltf::buffer::Data],
) -> Result<Vec<ModelPrimitive>, AssetError> {
    let mut primitives = Vec::new();
    let mut geometry: HashMap<(usize, usize), Option<Arc<MeshData>>> = HashMap::new();
    for (node, world) in instances {
        let Some(mesh) = node.mesh() else {
            continue;
        };
        for primitive in mesh.primitives() {
            let cached = match geometry.entry((mesh.index(), primitive.index())) {
                Entry::Occupied(entry) => entry.into_mut(),
                Entry::Vacant(entry) => {
                    entry.insert(convert_primitive(&primitive, buffers)?.map(Arc::new))
                }
            };
            if let Some(mesh_data) = cached {
                primitives.push(ModelPrimitive {
                    mesh: Arc::clone(mesh_data),
                    material: primitive.material().index(),
                    transform: *world,
                    name: mesh.name().or(node.name()).map(str::to_owned),
                });
            }
        }
    }
    Ok(primitives)
}

/// Converts one glTF primitive whose accessors passed
/// [`validate_primitive`]. Returns `Ok(None)` for primitives without
/// positions (which glTF says should not be rendered).
fn convert_primitive(
    primitive: &gltf::Primitive<'_>,
    buffers: &[gltf::buffer::Data],
) -> Result<Option<MeshData>, AssetError> {
    let reader = primitive.reader(|buffer| buffers.get(buffer.index()).map(|d| d.0.as_slice()));
    let Some(positions) = reader.read_positions() else {
        return Ok(None);
    };
    let positions: Vec<[f32; 3]> = positions.collect();
    if positions.is_empty() {
        return Ok(None);
    }
    let indices: Option<Vec<u32>> = reader.read_indices().map(|i| i.into_u32().collect());

    let (topology, indices) = match primitive.mode() {
        Mode::Points => (PrimitiveTopology::PointList, indices),
        Mode::Lines => (PrimitiveTopology::LineList, indices),
        Mode::LineStrip => (PrimitiveTopology::LineStrip, indices),
        Mode::Triangles => (PrimitiveTopology::TriangleList, indices),
        Mode::TriangleStrip => (PrimitiveTopology::TriangleStrip, indices),
        Mode::LineLoop => {
            let mut seq = indices.unwrap_or_else(|| sequence(positions.len()));
            if let Some(&first) = seq.first() {
                seq.push(first);
            }
            (PrimitiveTopology::LineStrip, Some(seq))
        }
        Mode::TriangleFan => {
            let seq = indices.unwrap_or_else(|| sequence(positions.len()));
            let list = match seq.split_first() {
                Some((&centre, rest)) => {
                    rest.windows(2).flat_map(|w| [centre, w[0], w[1]]).collect()
                }
                None => Vec::new(),
            };
            (PrimitiveTopology::TriangleList, Some(list))
        }
    };

    let mut builder = MeshBuilder::new().positions(&positions).topology(topology);
    if let Some(normals) = reader.read_normals() {
        builder = builder.normals(&normals.collect::<Vec<_>>());
    }
    if let Some(uvs) = reader.read_tex_coords(0) {
        builder = builder.uvs(&uvs.into_f32().collect::<Vec<_>>());
    }
    if let Some(colors) = reader.read_colors(0) {
        // glTF vertex colours are linear, like the engine's.
        builder = builder.colors(&colors.into_rgba_f32().collect::<Vec<_>>());
    }
    if let Some(indices) = indices {
        builder = builder.indices(Indices::compact(indices, topology));
    }
    let mesh = builder.build_standard()?;
    // Tangents from the file; otherwise computed where a normal map needs
    // them.
    let tangents = reader
        .read_tangents()
        .map(|t| t.collect::<Vec<[f32; 4]>>())
        .filter(|t| t.len() == positions.len());
    let normal_mapped =
        primitive.material().normal_texture().is_some() && mesh.topology.is_triangles();
    let mesh = match tangents {
        Some(tangents) => {
            let mut mesh = mesh.with_tangent_attribute()?;
            mesh.write_attribute(VertexSemantic::Tangent, 0, &tangents)?;
            mesh
        }
        None if normal_mapped => {
            let mut mesh = mesh.with_tangent_attribute()?;
            mesh.compute_tangents()?;
            mesh
        }
        None => mesh,
    };
    Ok(Some(mesh))
}

fn sequence(n: usize) -> Vec<u32> {
    (0..n).map(|i| i as u32).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::{IndexFormat, VertexSemantic};
    use crate::test_util::*;
    use glam::Vec3;

    // --- Minimal in-memory encoders (test only) ---------------------------

    fn crc32(bytes: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        for &b in bytes {
            crc ^= u32::from(b);
            for _ in 0..8 {
                crc = if crc & 1 != 0 {
                    (crc >> 1) ^ 0xEDB8_8320
                } else {
                    crc >> 1
                };
            }
        }
        !crc
    }

    fn adler32(bytes: &[u8]) -> u32 {
        let (mut a, mut b) = (1u32, 0u32);
        for &x in bytes {
            a = (a + u32::from(x)) % 65_521;
            b = (b + a) % 65_521;
        }
        (b << 16) | a
    }

    /// Encodes an RGBA8 PNG using a stored (uncompressed) deflate block.
    fn png_rgba(width: u32, height: u32, rgba: &[u8]) -> Vec<u8> {
        fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
            out.extend_from_slice(&(data.len() as u32).to_be_bytes());
            let mut typed = kind.to_vec();
            typed.extend_from_slice(data);
            out.extend_from_slice(&typed);
            out.extend_from_slice(&crc32(&typed).to_be_bytes());
        }
        let mut raw = Vec::new();
        for row in rgba.chunks_exact(width as usize * 4) {
            raw.push(0); // filter: none
            raw.extend_from_slice(row);
        }
        let len = raw.len() as u16;
        let mut zlib = vec![0x78, 0x01, 0x01];
        zlib.extend_from_slice(&len.to_le_bytes());
        zlib.extend_from_slice(&(!len).to_le_bytes());
        zlib.extend_from_slice(&raw);
        zlib.extend_from_slice(&adler32(&raw).to_be_bytes());

        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(&width.to_be_bytes());
        ihdr.extend_from_slice(&height.to_be_bytes());
        ihdr.extend_from_slice(&[8, 6, 0, 0, 0]); // 8-bit RGBA
        let mut png = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
        chunk(&mut png, b"IHDR", &ihdr);
        chunk(&mut png, b"IDAT", &zlib);
        chunk(&mut png, b"IEND", &[]);
        png
    }

    fn glb(json: &str, bin: &[u8]) -> Vec<u8> {
        let mut json = json.as_bytes().to_vec();
        while !json.len().is_multiple_of(4) {
            json.push(b' ');
        }
        let mut bin = bin.to_vec();
        while !bin.len().is_multiple_of(4) {
            bin.push(0);
        }
        let total = 12 + 8 + json.len() + 8 + bin.len();
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(b"glTF");
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&(total as u32).to_le_bytes());
        out.extend_from_slice(&(json.len() as u32).to_le_bytes());
        out.extend_from_slice(b"JSON");
        out.extend_from_slice(&json);
        out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        out.extend_from_slice(b"BIN\0");
        out.extend_from_slice(&bin);
        out
    }

    fn base64(bytes: &[u8]) -> String {
        const TABLE: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::new();
        for chunk in bytes.chunks(3) {
            let b = [
                chunk[0],
                *chunk.get(1).unwrap_or(&0),
                *chunk.get(2).unwrap_or(&0),
            ];
            let n = (u32::from(b[0]) << 16) | (u32::from(b[1]) << 8) | u32::from(b[2]);
            for i in 0..4 {
                if i <= chunk.len() {
                    out.push(TABLE[(n >> (18 - 6 * i) & 63) as usize] as char);
                } else {
                    out.push('=');
                }
            }
        }
        out
    }

    const QUAD_POSITIONS: [[f32; 3]; 4] = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
    ];

    /// The binary chunk of [`quad_glb`]: 48 bytes of positions, 12 of indices, then a PNG.
    fn quad_bin() -> Vec<u8> {
        let mut bin: Vec<u8> = bytemuck::cast_slice(&QUAD_POSITIONS).to_vec();
        bin.extend_from_slice(bytemuck::cast_slice(&[0u16, 1, 2, 0, 2, 3]));
        assert_eq!(bin.len(), 60);
        bin.extend_from_slice(&png_rgba(2, 1, &[255, 0, 0, 255, 0, 0, 255, 128]));
        bin
    }

    /// The numbers of [`quad_glb`] that locate data: `byteOffset` and `byteLength` of the three
    /// buffer views, then `byteOffset` and `count` of the two accessors.
    fn quad_ranges() -> [u64; 10] {
        let png_len = quad_bin().len() as u64 - 60;
        [0, 48, 48, 12, 60, png_len, 0, 4, 0, 6]
    }

    fn quad_glb() -> Vec<u8> {
        quad_glb_with(quad_ranges())
    }

    fn quad_glb_with(r: [u64; 10]) -> Vec<u8> {
        let bin = quad_bin();
        let json = format!(
            r#"{{
  "asset": {{"version": "2.0"}},
  "scene": 0,
  "scenes": [{{"nodes": [0]}}],
  "nodes": [
    {{"name": "parent", "translation": [10, 0, 0], "children": [1]}},
    {{"name": "child", "mesh": 0, "scale": [2, 2, 2]}}
  ],
  "meshes": [{{"name": "quad", "primitives": [{{"attributes": {{"POSITION": 0}}, "indices": 1, "material": 0}}]}}],
  "materials": [{{
    "name": "painted",
    "pbrMetallicRoughness": {{"baseColorFactor": [0.5, 0.25, 1.0, 0.8], "baseColorTexture": {{"index": 0}}}},
    "doubleSided": true,
    "alphaMode": "MASK",
    "alphaCutoff": 0.25
  }}],
  "textures": [{{"source": 0}}],
  "images": [{{"bufferView": 2, "mimeType": "image/png"}}],
  "buffers": [{{"byteLength": {total}}}],
  "bufferViews": [
    {{"buffer": 0, "byteOffset": {}, "byteLength": {}, "target": 34962}},
    {{"buffer": 0, "byteOffset": {}, "byteLength": {}, "target": 34963}},
    {{"buffer": 0, "byteOffset": {}, "byteLength": {}}}
  ],
  "accessors": [
    {{"bufferView": 0, "byteOffset": {}, "componentType": 5126, "count": {}, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0]}},
    {{"bufferView": 1, "byteOffset": {}, "componentType": 5123, "count": {}, "type": "SCALAR"}}
  ]
}}"#,
            r[0],
            r[1],
            r[2],
            r[3],
            r[4],
            r[5],
            r[6],
            r[7],
            r[8],
            r[9],
            total = bin.len()
        );
        glb(&json, &bin)
    }

    #[test]
    fn loads_minimal_glb() {
        let model = GltfLoader::new().load(&quad_glb()).unwrap();
        assert_eq!(model.primitives.len(), 1);
        let prim = &model.primitives[0];
        assert_eq!(prim.name.as_deref(), Some("quad"));
        assert_eq!(prim.material, Some(0));

        let mesh = &prim.mesh;
        assert!(mesh.layout.is_standard());
        assert_eq!(mesh.vertex_count, 4);
        assert_eq!(mesh.element_count(), 6);
        assert_eq!(mesh.indices.as_ref().unwrap().format(), IndexFormat::Uint16);
        assert_eq!(mesh.topology, PrimitiveTopology::TriangleList);
        let local = mesh.bounds();
        assert_vec3(local.min, Vec3::ZERO, EPS);
        assert_vec3(local.max, Vec3::new(1.0, 1.0, 0.0), EPS);
        // Missing normals were computed from the CCW winding.
        for n in mesh
            .read_attribute::<[f32; 3]>(VertexSemantic::Normal)
            .unwrap()
        {
            assert_eq!(n, [0.0, 0.0, 1.0]);
        }

        // Parent translation and child scale are flattened.
        let expected =
            Mat4::from_translation(Vec3::new(10.0, 0.0, 0.0)) * Mat4::from_scale(Vec3::splat(2.0));
        assert_mat4(prim.transform, expected, EPS);
        let world = model.bounds();
        assert_vec3(world.min, Vec3::new(10.0, 0.0, 0.0), EPS);
        assert_vec3(world.max, Vec3::new(12.0, 2.0, 0.0), EPS);

        // Material and embedded texture.
        assert_eq!(model.materials.len(), 1);
        let material = &model.materials[0];
        assert_eq!(material.name.as_deref(), Some("painted"));
        assert_eq!(material.base_color, Color::new(0.5, 0.25, 1.0, 0.8));
        assert_eq!(material.base_color_texture, Some(0));
        assert!(material.double_sided);
        assert_eq!(material.alpha_mode, AlphaMode::Mask(0.25));
        assert_eq!(model.images.len(), 1);
        let image = &model.images[0];
        assert_eq!((image.width, image.height), (2, 1));
        assert_eq!(image.format, PixelFormat::Rgba8UnormSrgb);
        assert_eq!(image.get_pixel(0, 0), Some([255, 0, 0, 255]));
        assert_eq!(image.get_pixel(1, 0), Some([0, 0, 255, 128]));
        assert!(model.validate().is_ok());
    }

    #[test]
    fn loads_pbr_materials_and_tangents() {
        let uvs: [[f32; 2]; 4] = [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];
        let tangents: [[f32; 4]; 4] = [[0.0, 1.0, 0.0, -1.0]; 4];
        let mut bin: Vec<u8> = bytemuck::cast_slice(&QUAD_POSITIONS).to_vec(); // 0..48
        bin.extend_from_slice(bytemuck::cast_slice(&uvs)); // 48..80
        bin.extend_from_slice(bytemuck::cast_slice(&tangents)); // 80..144
        bin.extend_from_slice(bytemuck::cast_slice(&[0u16, 1, 2, 0, 2, 3])); // 144..156
        bin.extend_from_slice(&[0; 4]); // 156..160
        let png = png_rgba(1, 1, &[128, 64, 32, 255]);
        let png_len = png.len();
        bin.extend_from_slice(&png);
        let json = format!(
            r#"{{
  "asset": {{"version": "2.0"}},
  "nodes": [{{"mesh": 0}}, {{"mesh": 1}}],
  "meshes": [
    {{"primitives": [{{"attributes": {{"POSITION": 0, "TEXCOORD_0": 1}}, "indices": 3, "material": 0}}]}},
    {{"primitives": [{{"attributes": {{"POSITION": 0, "TEXCOORD_0": 1, "TANGENT": 2}}, "indices": 3, "material": 0}}]}}
  ],
  "materials": [{{
    "pbrMetallicRoughness": {{
      "baseColorTexture": {{"index": 0}},
      "metallicFactor": 0.25,
      "roughnessFactor": 0.75,
      "metallicRoughnessTexture": {{"index": 0}}
    }},
    "normalTexture": {{"index": 0, "scale": 0.5}},
    "occlusionTexture": {{"index": 0, "strength": 0.3}},
    "emissiveFactor": [1.0, 0.5, 0.0]
  }}],
  "textures": [{{"source": 0}}],
  "images": [{{"bufferView": 4, "mimeType": "image/png"}}],
  "buffers": [{{"byteLength": {total}}}],
  "bufferViews": [
    {{"buffer": 0, "byteOffset": 0, "byteLength": 48}},
    {{"buffer": 0, "byteOffset": 48, "byteLength": 32}},
    {{"buffer": 0, "byteOffset": 80, "byteLength": 64}},
    {{"buffer": 0, "byteOffset": 144, "byteLength": 12}},
    {{"buffer": 0, "byteOffset": 160, "byteLength": {png_len}}}
  ],
  "accessors": [
    {{"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0]}},
    {{"bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC2"}},
    {{"bufferView": 2, "componentType": 5126, "count": 4, "type": "VEC4"}},
    {{"bufferView": 3, "componentType": 5123, "count": 6, "type": "SCALAR"}}
  ]
}}"#,
            total = bin.len()
        );
        let model = GltfLoader::new().load(&glb(&json, &bin)).unwrap();

        let material = &model.materials[0];
        assert_eq!((material.metallic, material.roughness), (0.25, 0.75));
        assert_eq!(material.normal_scale, 0.5);
        assert_eq!(material.occlusion_strength, 0.3);
        assert_eq!(material.emissive, Color::rgb(1.0, 0.5, 0.0));
        // One image, used as colour and as data: decoded once each way.
        assert_eq!(model.images.len(), 2);
        let colour = &model.images[material.base_color_texture.unwrap()];
        assert_eq!(colour.format, PixelFormat::Rgba8UnormSrgb);
        for data in [
            material.metallic_roughness_texture,
            material.normal_texture,
            material.occlusion_texture,
        ] {
            let image = &model.images[data.unwrap()];
            assert_eq!(image.format, PixelFormat::Rgba8Unorm);
            assert_eq!(image.get_pixel(0, 0), Some([128, 64, 32, 255]));
        }
        assert_eq!(material.metallic_roughness_texture, material.normal_texture);
        assert!(model.validate().is_ok());

        // Normal-mapped without TANGENT: computed (u grows along +X).
        let computed: Vec<[f32; 4]> = model.primitives[0]
            .mesh
            .read_attribute::<[f32; 4]>(VertexSemantic::Tangent)
            .unwrap()
            .collect();
        for [x, y, z, w] in computed {
            assert_f32(x, 1.0, EPS);
            assert_f32(y.abs() + z.abs(), 0.0, EPS);
            assert_eq!(w.abs(), 1.0);
        }
        // With TANGENT: the file's values.
        let read: Vec<[f32; 4]> = model.primitives[1]
            .mesh
            .read_attribute::<[f32; 4]>(VertexSemantic::Tangent)
            .unwrap()
            .collect();
        assert_eq!(read, tangents.to_vec());
    }

    #[test]
    fn loads_embedded_gltf_with_fan_and_colors() {
        let colors: [[f32; 4]; 4] = [[1.0, 0.0, 0.0, 1.0]; 4];
        let mut bin: Vec<u8> = bytemuck::cast_slice(&QUAD_POSITIONS).to_vec();
        bin.extend_from_slice(bytemuck::cast_slice(&colors));
        let json = format!(
            r#"{{
  "asset": {{"version": "2.0"}},
  "nodes": [{{"mesh": 0, "matrix": [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,-3,1]}}],
  "meshes": [{{"primitives": [{{"attributes": {{"POSITION": 0, "COLOR_0": 1}}, "mode": 6}}]}}],
  "buffers": [{{"byteLength": {len}, "uri": "data:application/octet-stream;base64,{data}"}}],
  "bufferViews": [
    {{"buffer": 0, "byteOffset": 0, "byteLength": 48}},
    {{"buffer": 0, "byteOffset": 48, "byteLength": 64}}
  ],
  "accessors": [
    {{"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0]}},
    {{"bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC4"}}
  ]
}}"#,
            len = bin.len(),
            data = base64(&bin)
        );
        let loader = GltfLoader;
        assert!(loader.supports_extension("gltf"));
        let model = loader.load(json.as_bytes()).unwrap();
        assert_eq!(
            model.primitives.len(),
            1,
            "scene-less node is treated as a root"
        );
        let prim = &model.primitives[0];
        assert!(prim.material.is_none());
        assert!(model.materials.is_empty() && model.images.is_empty());
        // The fan became a two-triangle list.
        assert_eq!(prim.mesh.topology, PrimitiveTopology::TriangleList);
        assert_eq!(
            prim.mesh
                .indices
                .as_ref()
                .unwrap()
                .iter()
                .collect::<Vec<_>>(),
            vec![0, 1, 2, 0, 2, 3]
        );
        let c: Vec<[f32; 4]> = prim
            .mesh
            .read_attribute(VertexSemantic::Color(0))
            .unwrap()
            .collect();
        assert_eq!(c, colors.to_vec());
        assert_vec3(model.bounds().min, Vec3::new(0.0, 0.0, -3.0), EPS);
    }

    #[test]
    fn rejects_external_references() {
        let json = r#"{
  "asset": {"version": "2.0"},
  "buffers": [{"byteLength": 4, "uri": "geometry.bin"}]
}"#;
        match GltfLoader.load(json.as_bytes()) {
            Err(AssetError::ExternalReference(uri)) => assert_eq!(uri, "geometry.bin"),
            other => panic!("expected ExternalReference, got {other:?}"),
        }
    }

    #[test]
    fn rejects_garbage() {
        assert!(matches!(
            GltfLoader.load(b"not a model"),
            Err(AssetError::Parse(_))
        ));
        assert!(matches!(GltfLoader.load(&[]), Err(AssetError::Parse(_))));
        // Truncated GLB.
        let bytes = quad_glb();
        assert!(matches!(
            GltfLoader.load(&bytes[..40]),
            Err(AssetError::Parse(_))
        ));
    }

    #[test]
    fn an_image_view_outside_its_buffer_is_a_parse_error() {
        // A 4-byte buffer whose image view starts at its end.
        let json = r#"{"asset":{"version":"2.0"},"buffers":[{"uri":"data:application/octet-stream;base64,AAAAAA==","byteLength":4}],"bufferViews":[{"buffer":0,"byteOffset":4,"byteLength":4}],"images":[{"bufferView":0,"mimeType":"image/png"}],"textures":[{"source":0}],"materials":[{"pbrMetallicRoughness":{"baseColorTexture":{"index":0}}}]}"#;
        match GltfLoader.load(json.as_bytes()) {
            Err(AssetError::Parse(message)) => assert!(message.contains("view 0"), "{message}"),
            other => panic!("expected a parse error, got {other:?}"),
        }
    }

    #[test]
    fn an_accessor_past_its_view_is_a_parse_error() {
        let mut ranges = quad_ranges();
        ranges[7] = 5; // five positions in a view of four
        match GltfLoader.load(&quad_glb_with(ranges)) {
            Err(AssetError::Parse(message)) => assert!(message.contains("accessor 0"), "{message}"),
            other => panic!("expected a parse error, got {other:?}"),
        }
    }

    /// Mutates the byte ranges only, so every broken case stops in `validate_ranges`. The
    /// accessor semantics and the node hierarchy are covered by `tests/gltf_malformed.rs`
    /// (`semantic_mutations_never_panic` and one fixture per known panic).
    #[test]
    fn mutated_documents_never_panic() {
        let valid = quad_ranges();
        assert!(GltfLoader.load(&quad_glb_with(valid)).is_ok());
        let total = quad_bin().len() as u64;
        // A fixed-seed linear congruential generator: the same 500 documents every run.
        let mut state: u64 = 0x5DEE_CE66_D1CE_4E5B;
        let mut next = move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            state >> 33
        };
        let mut panicked = Vec::new();
        for case in 0..500 {
            let mut ranges = valid;
            for value in ranges.iter_mut() {
                let original = *value;
                *value = match next() % 10 {
                    0 => original,
                    1 => original + 1,
                    2 => original.saturating_sub(1),
                    3 => 0,
                    4 => total,
                    5 => total + 1 + next() % 64,
                    6 => u64::from(u32::MAX),
                    7 => 1 << 31,
                    _ => next() % (2 * total),
                };
            }
            let document = quad_glb_with(ranges);
            if std::panic::catch_unwind(|| GltfLoader.load(&document)).is_err() {
                panicked.push((case, ranges));
            }
        }
        assert!(
            panicked.is_empty(),
            "{} panics, first: {:?}",
            panicked.len(),
            panicked.first()
        );
    }

    #[test]
    fn a_strip_keeps_32_bit_indices_when_one_is_65535() {
        // Index 65 535 must not become a 16-bit primitive restart.
        let positions = vec![[0.0f32; 3]; 65_536];
        let mut bin: Vec<u8> = bytemuck::cast_slice(&positions).to_vec();
        bin.extend_from_slice(bytemuck::cast_slice(&[0u32, 1, 65_535, 2]));
        let json = format!(
            r#"{{
  "asset": {{"version": "2.0"}},
  "meshes": [{{"primitives": [{{"attributes": {{"POSITION": 0}}, "indices": 1, "mode": 5}}]}}],
  "nodes": [{{"mesh": 0}}],
  "buffers": [{{"byteLength": {total}}}],
  "bufferViews": [
    {{"buffer": 0, "byteOffset": 0, "byteLength": {positions}}},
    {{"buffer": 0, "byteOffset": {positions}, "byteLength": 16}}
  ],
  "accessors": [
    {{"bufferView": 0, "componentType": 5126, "count": 65536, "type": "VEC3", "min": [0, 0, 0], "max": [0, 0, 0]}},
    {{"bufferView": 1, "componentType": 5125, "count": 4, "type": "SCALAR"}}
  ]
}}"#,
            total = bin.len(),
            positions = 65_536 * 12
        );
        let model = GltfLoader.load(&glb(&json, &bin)).unwrap();
        let mesh = &model.primitives[0].mesh;
        assert_eq!(mesh.topology, PrimitiveTopology::TriangleStrip);
        assert_eq!(mesh.indices.as_ref().unwrap().format(), IndexFormat::Uint32);
    }

    #[test]
    fn extensions_list() {
        assert_eq!(GltfLoader.extensions(), &["glb", "gltf"]);
        assert!(GltfLoader.supports_extension(".GLB"));
        assert!(!GltfLoader.supports_extension("obj"));
    }
}
