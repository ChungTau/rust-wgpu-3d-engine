//! A [`ModelLoader`] for glTF 2.0 (enabled by the `gltf` cargo feature).
//!
//! [`GltfLoader`] loads **static geometry** from binary glTF (`.glb`) and
//! from self-contained `.gltf` JSON whose buffers and images are embedded as
//! `data:` URIs:
//!
//! * per primitive: `POSITION`, `NORMAL`, `TEXCOORD_0`, `COLOR_0` and
//!   indices, converted to the [standard vertex layout](crate::VertexLayout::standard)
//!   with flat normals generated for triangles that omit `NORMAL`;
//! * node transforms of the default scene (or the first scene), flattened
//!   into each [`ModelPrimitive::transform`];
//! * supplied `TANGENT` where `NORMAL` is present. Normal-mapped triangles
//!   without usable tangents get generated tangents, with vertex splits at
//!   mirrored UV edges;
//! * materials (metallic-roughness): base colour factor and texture
//!   (decoded to `Rgba8UnormSrgb`), metallic and roughness factors and
//!   texture, normal texture and scale, occlusion texture and strength
//!   (decoded to `Rgba8Unorm`), emissive factor, `doubleSided` and alpha
//!   mode;
//! * topologies: points, lines, line strips, triangles and triangle strips
//!   map directly; line loops become line strips and triangle fans become
//!   triangle lists. Triangles needing flat normals become unindexed
//!   triangle lists, omitting unused vertices. A strip needing a tangent
//!   split becomes a triangle list.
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
//! Offline tools can opt into bounded [`GltfLoader::discover`] and
//! [`GltfLoader::load_geometry_only`] with a caller-provided resolver.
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
//!   to its own count. Vertex attribute counts must match `POSITION`.
//!   Sparse indices must be strictly increasing and within their accessor
//!   ([`AssetError::Parse`]);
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
//! * [`GltfResourceLimits`] sets opt-in bounds for encoded input, JSON
//!   document storage, resolved buffers, and images via [`GltfLoader::load_with_resource_limits`].

use std::collections::hash_map::Entry;
use std::collections::HashMap;
use std::sync::Arc;

use crate::asset::{AssetError, ModelData, ModelLoader, ModelPrimitive};
use crate::mesh::MeshData;

mod admission;
mod buffers;
mod discovery;
mod geometry;
mod images;
mod offline_image;
mod offline_source;

pub use discovery::{
    GltfDiscoveredMaterial, GltfDiscovery, GltfDiscoveryLimits, GltfImageSource, GltfMagFilter,
    GltfMinFilter, GltfSampler, GltfSourceImage, GltfTextureRole, GltfTextureUse, GltfWrapMode,
};
pub use offline_image::{
    decode_gltf_image, probe_gltf_image, GltfDecodedImage, GltfDecodedImageFormat, GltfImageInfo,
    GltfImageMime,
};
pub use offline_source::{GltfExternalKind, GltfExternalRequest};

use admission::{parse_document, scene_instances, Instance, ParsedDocument};
use buffers::{load_buffers, validate_ranges, BufferBytes};
use geometry::convert_primitive;
use images::{convert_material, load_images};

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
        self.load_with_resource_limits(bytes, limits, &GltfResourceLimits::UNLIMITED)
    }

    /// Loads a model with geometry limits and optional input, document, buffer, and image limits.
    ///
    /// # Errors
    ///
    /// Returns [`AssetError::Unsupported`] when a configured limit is exceeded,
    /// or any error returned by [`ModelLoader::load`].
    pub fn load_with_resource_limits(
        &self,
        bytes: &[u8],
        limits: &GltfLimits,
        resources: &GltfResourceLimits,
    ) -> Result<ModelData, AssetError> {
        let ParsedDocument { document, blob, .. } = parse_document(bytes, resources)?;
        let buffers = load_buffers(&document, blob, resources)?;
        validate_ranges(&document)?;
        // Finish geometry admission before decoding images or collecting vertices.
        let instances = scene_instances(&document, &buffers, limits)?;
        let (images, image_remap) = load_images(&document, &buffers, resources)?;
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
    /// vertex stride (including tangents where used) per vertex and 4 bytes
    /// per index, accounting for both source accessors and the maximum
    /// expansion during topology, normal and tangent generation.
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

    /// No configured geometry bound. Platform capacity and renderer element limits still apply.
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

/// Optional resource limits for one glTF load, in addition to [`GltfLimits`].
///
/// [`ModelLoader::load`] and [`GltfLoader::load_with_limits`] use
/// [`Self::UNLIMITED`]. Codec limits and addressable allocation sizes still apply.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct GltfResourceLimits {
    /// Byte length of the original GLB or JSON slice, checked before parsing.
    pub max_input_bytes: u64,
    /// Conservative charge ceiling for JSON document storage, parser scratch and
    /// diagnostics, in bytes. The check runs before typed decoding and excludes
    /// the encoded input itself, including GLB BIN chunks, and decoded resources.
    /// `None` uses a 256 MiB ceiling with a finite input limit and otherwise
    /// leaves document admission disabled. `Some(u64::MAX)` explicitly disables
    /// it. A finite ceiling allows at most 127 nested JSON containers, including
    /// in ignored fields. Bounded admission rejects the JSON decoder's
    /// reserved raw-value object key, including escaped spellings, and
    /// retains only the first dependency validation error.
    pub max_document_bytes: Option<u64>,
    /// Sum of resolved BIN and data URI payload lengths across all buffers.
    pub max_buffer_bytes: u64,
    /// Maximum width of one decoded image.
    pub max_image_width: u32,
    /// Maximum height of one decoded image.
    pub max_image_height: u32,
    /// Sum of retained RGBA8 pixel bytes across all outputs. An image used
    /// for both color and data contributes twice.
    pub max_image_bytes: u64,
    /// Upper bound on temporary image payload bytes live during one decode
    /// or conversion. Includes URI payloads, the JPEG decoder's encoded copy,
    /// and native pixel data before conversion. Retained outputs are counted
    /// separately. Codec scratch, metadata and allocator overhead are excluded.
    pub max_image_transient_bytes: u64,
}

impl GltfResourceLimits {
    /// No configured bounds on input, the JSON document, buffers or images.
    pub const UNLIMITED: Self = Self {
        max_input_bytes: u64::MAX,
        max_document_bytes: None,
        max_buffer_bytes: u64::MAX,
        max_image_width: u32::MAX,
        max_image_height: u32::MAX,
        max_image_bytes: u64::MAX,
        max_image_transient_bytes: u64::MAX,
    };
}

impl Default for GltfResourceLimits {
    fn default() -> Self {
        Self::UNLIMITED
    }
}

/// Converts each distinct primitive once and emits its instances in scene order.
fn convert_instances(
    instances: &[Instance<'_>],
    buffers: &[impl BufferBytes],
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::asset::AlphaMode;
    use crate::color::Color;
    use crate::image::PixelFormat;
    use crate::mesh::{IndexFormat, PrimitiveTopology, VertexSemantic};
    use crate::test_util::*;
    use glam::{Mat4, Vec3};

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

    fn png_rgba(width: u32, height: u32, rgba: &[u8]) -> Vec<u8> {
        png(width, height, 6, rgba)
    }

    /// Encodes an RGB8 or RGBA8 PNG with a stored deflate block.
    fn png(width: u32, height: u32, color_type: u8, pixels: &[u8]) -> Vec<u8> {
        fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
            out.extend_from_slice(&(data.len() as u32).to_be_bytes());
            let mut typed = kind.to_vec();
            typed.extend_from_slice(data);
            out.extend_from_slice(&typed);
            out.extend_from_slice(&crc32(&typed).to_be_bytes());
        }
        let mut raw = Vec::new();
        let channels = if color_type == 6 { 4 } else { 3 };
        for row in pixels.chunks_exact(width as usize * channels) {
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
        ihdr.extend_from_slice(&[8, color_type, 0, 0, 0]);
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
        assert_eq!(mesh.vertex_count, 6);
        assert_eq!(mesh.element_count(), 6);
        assert!(mesh.indices.is_none());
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
        let supplied_normals = [[-0.0f32, 0.0, 1.0]; 4];
        bin.extend_from_slice(bytemuck::cast_slice(&supplied_normals)); // 160..208
        let png = png_rgba(1, 1, &[128, 64, 32, 255]);
        let png_len = png.len();
        bin.extend_from_slice(&png);
        let json = format!(
            r#"{{
  "asset": {{"version": "2.0"}},
  "nodes": [{{"mesh": 0}}, {{"mesh": 1}}, {{"mesh": 2}}],
  "meshes": [
    {{"primitives": [{{"attributes": {{"POSITION": 0, "TEXCOORD_0": 1}}, "indices": 3, "material": 0}}]}},
    {{"primitives": [{{"attributes": {{"POSITION": 0, "TEXCOORD_0": 1, "TANGENT": 2, "NORMAL": 4}}, "indices": 3, "material": 0}}]}},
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
    {{"buffer": 0, "byteOffset": 208, "byteLength": {png_len}}},
    {{"buffer": 0, "byteOffset": 160, "byteLength": 48}}
  ],
  "accessors": [
    {{"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0]}},
    {{"bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC2"}},
    {{"bufferView": 2, "componentType": 5126, "count": 4, "type": "VEC4"}},
    {{"bufferView": 3, "componentType": 5123, "count": 6, "type": "SCALAR"}},
    {{"bufferView": 5, "componentType": 5126, "count": 4, "type": "VEC3"}}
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
        // One image decoded into two outputs for color and data.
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
        for &[x, y, z, w] in &computed {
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
        let normals: Vec<[f32; 3]> = model.primitives[1]
            .mesh
            .read_attribute(VertexSemantic::Normal)
            .unwrap()
            .collect();
        assert_eq!(
            bytemuck::cast_slice::<_, u8>(&normals),
            bytemuck::cast_slice::<_, u8>(&supplied_normals)
        );
        // Without NORMAL, supplied tangents are ignored and generated afresh.
        let regenerated: Vec<[f32; 4]> = model.primitives[2]
            .mesh
            .read_attribute(VertexSemantic::Tangent)
            .unwrap()
            .collect();
        assert_eq!(regenerated, computed);
    }

    #[test]
    fn loads_embedded_gltf_with_fan_and_colors() {
        let colors: [[f32; 4]; 4] = [
            [1.0, 0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 0.5],
            [0.0, 0.0, 1.0, 0.25],
            [0.0, 1.0, 1.0, 0.0],
        ];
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
        assert!(prim.mesh.indices.is_none());
        let order = [0, 1, 2, 0, 2, 3];
        let positions: Vec<[f32; 3]> = prim
            .mesh
            .read_attribute(VertexSemantic::Position)
            .unwrap()
            .collect();
        assert_eq!(positions, order.map(|i| QUAD_POSITIONS[i]));
        let c: Vec<[f32; 4]> = prim
            .mesh
            .read_attribute(VertexSemantic::Color(0))
            .unwrap()
            .collect();
        assert_eq!(c, order.map(|i| colors[i]));
        assert_vec3(model.bounds().min, Vec3::new(0.0, 0.0, -3.0), EPS);
    }

    fn resource_load(bytes: &[u8], limits: &GltfResourceLimits) -> Result<ModelData, AssetError> {
        GltfLoader.load_with_resource_limits(bytes, &GltfLimits::DEFAULT, limits)
    }

    fn assert_resource_limit(bytes: &[u8], limits: &GltfResourceLimits, field: &str) {
        let result = resource_load(bytes, limits);
        assert!(
            matches!(result, Err(AssetError::Unsupported(ref msg)) if msg.contains(field)),
            "expected {field}, got {result:?}"
        );
    }

    #[test]
    fn glb_view_image_and_bin_limits_are_inclusive() {
        let bytes = quad_glb();
        let mut limits = GltfResourceLimits::UNLIMITED;
        limits.max_buffer_bytes = quad_bin().len().next_multiple_of(4) as u64;
        limits.max_image_width = 2;
        limits.max_image_height = 1;
        limits.max_image_bytes = 8;
        limits.max_image_transient_bytes = 8;
        let model = resource_load(&bytes, &limits).unwrap();
        assert_eq!(model.images[0].pixels, [255, 0, 0, 255, 0, 0, 255, 128]);

        let mut below = limits;
        below.max_buffer_bytes -= 1;
        assert_resource_limit(&bytes, &below, "max_buffer_bytes");
        let mut below = limits;
        below.max_image_width -= 1;
        assert_resource_limit(&bytes, &below, "max_image_width");
        let mut below = limits;
        below.max_image_height -= 1;
        assert_resource_limit(&bytes, &below, "max_image_height");
        let mut below = limits;
        below.max_image_bytes -= 1;
        assert_resource_limit(&bytes, &below, "max_image_bytes");
        let mut below = limits;
        below.max_image_transient_bytes -= 1;
        assert_resource_limit(&bytes, &below, "max_image_transient_bytes");
    }

    fn two_image_uris(mime: &str, encoded: &str) -> String {
        format!(
            r#"{{
                "asset": {{"version": "2.0"}},
                "images": [
                    {{"uri": "data:{mime};base64,{encoded}"}},
                    {{"uri": "data:{mime};base64,{encoded}"}}
                ],
                "textures": [{{"source": 0}}, {{"source": 1}}],
                "materials": [
                    {{"normalTexture": {{"index": 0}}}},
                    {{"pbrMetallicRoughness": {{"baseColorTexture": {{"index": 0}}}}}},
                    {{"pbrMetallicRoughness": {{"baseColorTexture": {{"index": 1}}}}}}
                ]
            }}"#
        )
    }

    #[test]
    fn cumulative_and_transient_png_limits_charge_dual_use_and_distinct_images() {
        let png = png(2, 1, 2, &[20, 30, 40, 50, 60, 70]);
        let json = two_image_uris("image/png", &base64(&png));
        let expected = GltfLoader.load(json.as_bytes()).unwrap();

        let mut limits = GltfResourceLimits::UNLIMITED;
        limits.max_image_bytes = 24;
        // The temporary URI payload and native pixel upper bound.
        limits.max_image_transient_bytes = png.len() as u64 + 8;
        let model = resource_load(json.as_bytes(), &limits).unwrap();
        assert_eq!(model.images, expected.images);
        assert_eq!(model.images[0].format, PixelFormat::Rgba8Unorm);
        assert_eq!(model.images[1].format, PixelFormat::Rgba8UnormSrgb);
        assert_eq!(model.images[0].pixels, [20, 30, 40, 255, 50, 60, 70, 255]);
        assert_eq!(model.images[0].pixels, model.images[1].pixels);
        assert_eq!(model.images[1].pixels, model.images[2].pixels);
        assert_eq!(model.materials[0].normal_texture, Some(0));
        assert_eq!(model.materials[1].base_color_texture, Some(1));
        assert_eq!(model.materials[2].base_color_texture, Some(2));

        limits.max_image_bytes -= 1;
        assert_resource_limit(json.as_bytes(), &limits, "max_image_bytes");
        limits.max_image_bytes += 1;
        limits.max_image_transient_bytes -= 1;
        assert_resource_limit(json.as_bytes(), &limits, "max_image_transient_bytes");
    }

    #[test]
    fn jpeg_uri_limits_charge_encoded_copy_and_pixels() {
        // 2x1 grayscale JPEG from a two-pixel PGM (64, 160), quality 100.
        const JPEG: &str = "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQH/wAALCAABAAIBAREA/8QAFAABAAAAAAAAAAAAAAAAAAAACP/EABoQAAEFAQAAAAAAAAAAAAAAAAcABQg3d7b/2gAIAQEAAD8AUEeqBB2PjPi2Rf/Z";
        const ENCODED_BYTES: u64 = 174;
        let json = two_image_uris("image/jpeg", JPEG);
        let mut limits = GltfResourceLimits::UNLIMITED;
        limits.max_image_width = 2;
        limits.max_image_height = 1;
        limits.max_image_bytes = 24;
        limits.max_image_transient_bytes = 2 * ENCODED_BYTES + 8;
        let model = resource_load(json.as_bytes(), &limits).unwrap();
        assert_eq!(
            model.images[0].pixels,
            [64, 64, 64, 255, 160, 160, 160, 255]
        );
        assert_eq!(model.images[0].pixels, model.images[1].pixels);
        limits.max_image_transient_bytes -= 1;
        assert_resource_limit(json.as_bytes(), &limits, "max_image_transient_bytes");
    }

    #[test]
    fn image_header_budget_precedes_decode() {
        let mut png = png_rgba(2, 1, &[0; 8]);
        // Leave IHDR available while removing the pixel stream. The budget
        // must refuse the otherwise malformed image before the decoder runs.
        png.truncate(33);
        let json = two_image_uris("image/png", &base64(&png));
        let mut limits = GltfResourceLimits::UNLIMITED;
        limits.max_image_width = 1;
        assert_resource_limit(json.as_bytes(), &limits, "max_image_width");

        limits.max_image_width = 2;
        assert!(matches!(
            resource_load(json.as_bytes(), &limits),
            Err(AssetError::Parse(_))
        ));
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
        let normals = vec![[0.0f32, 0.0, 1.0]; positions.len()];
        bin.extend_from_slice(bytemuck::cast_slice(&normals));
        bin.extend_from_slice(bytemuck::cast_slice(&[0u32, 1, 65_535, 2]));
        let json = format!(
            r#"{{
  "asset": {{"version": "2.0"}},
  "meshes": [{{"primitives": [{{"attributes": {{"POSITION": 0, "NORMAL": 2}}, "indices": 1, "mode": 5}}]}}],
  "nodes": [{{"mesh": 0}}],
  "buffers": [{{"byteLength": {total}}}],
  "bufferViews": [
    {{"buffer": 0, "byteOffset": 0, "byteLength": {positions}}},
    {{"buffer": 0, "byteOffset": {index_offset}, "byteLength": 16}},
    {{"buffer": 0, "byteOffset": {positions}, "byteLength": {positions}}}
  ],
  "accessors": [
    {{"bufferView": 0, "componentType": 5126, "count": 65536, "type": "VEC3", "min": [0, 0, 0], "max": [0, 0, 0]}},
    {{"bufferView": 1, "componentType": 5125, "count": 4, "type": "SCALAR"}},
    {{"bufferView": 2, "componentType": 5126, "count": 65536, "type": "VEC3"}}
  ]
}}"#,
            total = bin.len(),
            positions = 65_536 * 12,
            index_offset = 65_536 * 24
        );
        let model = GltfLoader.load(&glb(&json, &bin)).unwrap();
        let mesh = &model.primitives[0].mesh;
        assert_eq!(mesh.topology, PrimitiveTopology::TriangleStrip);
        assert_eq!(mesh.indices.as_ref().unwrap().format(), IndexFormat::Uint32);
    }

    fn geometry_glb(
        mode: u32,
        positions: &[[f32; 3]],
        normals: Option<&[[f32; 3]]>,
        uvs: Option<&[[f32; 2]]>,
        indices: Option<&[u16]>,
        normal_mapped: bool,
    ) -> Vec<u8> {
        let mut bin = Vec::new();
        let mut views = Vec::new();
        let mut accessors = Vec::new();
        let mut attributes = Vec::new();
        let mut accessor = |data: &[u8],
                            count: usize,
                            kind: &str,
                            component: u32,
                            min_max: &str| {
            let index = views.len();
            views.push(format!(
                r#"{{"buffer":0,"byteOffset":{},"byteLength":{}}}"#,
                bin.len(),
                data.len(),
            ));
            accessors.push(format!(
                r#"{{"bufferView":{index},"type":"{kind}","componentType":{component},"count":{count}{min_max}}}"#
            ));
            bin.extend_from_slice(data);
            index
        };
        let position = accessor(
            bytemuck::cast_slice(positions),
            positions.len(),
            "VEC3",
            5126,
            r#","min":[0,0,0],"max":[10,10,10]"#,
        );
        attributes.push(format!(r#""POSITION":{position}"#));
        if let Some(normals) = normals {
            let id = accessor(
                bytemuck::cast_slice(normals),
                normals.len(),
                "VEC3",
                5126,
                "",
            );
            attributes.push(format!(r#""NORMAL":{id}"#));
        }
        if let Some(uvs) = uvs {
            let id = accessor(bytemuck::cast_slice(uvs), uvs.len(), "VEC2", 5126, "");
            attributes.push(format!(r#""TEXCOORD_0":{id}"#));
        }
        let indices = indices.map_or_else(String::new, |indices| {
            let id = accessor(
                bytemuck::cast_slice(indices),
                indices.len(),
                "SCALAR",
                5123,
                "",
            );
            format!(r#","indices":{id}"#)
        });
        let (material, material_records) = if normal_mapped {
            let png = base64(&png_rgba(1, 1, &[128, 128, 255, 255]));
            (
                r#","material":0"#,
                format!(
                    r#","materials":[{{"normalTexture":{{"index":0}}}}],"textures":[{{"source":0}}],"images":[{{"uri":"data:image/png;base64,{png}"}}]"#
                ),
            )
        } else {
            ("", String::new())
        };
        let json = format!(
            r#"{{"asset":{{"version":"2.0"}},
              "nodes":[{{"mesh":0}}],
              "meshes":[{{"primitives":[{{"mode":{mode},"attributes":{{{attributes}}}{indices}{material}}}]}}],
              "buffers":[{{"byteLength":{bytes}}}],"bufferViews":[{views}],"accessors":[{accessors}]
              {material_records}}}"#,
            attributes = attributes.join(","),
            bytes = bin.len(),
            views = views.join(","),
            accessors = accessors.join(","),
        );
        glb(&json, &bin)
    }

    #[test]
    fn missing_normals_keep_folded_faces_flat_in_all_triangle_modes() {
        let positions = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [10.0, 10.0, 10.0], // Unreferenced by any face.
        ];
        for (mode, indices, order) in [
            (4, &[0, 1, 2, 0, 2, 3][..], [0, 1, 2, 0, 2, 3]),
            (5, &[1, 2, 0, 3][..], [1, 2, 0, 0, 2, 3]),
            (6, &[0, 1, 2, 3][..], [0, 1, 2, 0, 2, 3]),
        ] {
            let bytes = geometry_glb(mode, &positions, None, None, Some(indices), false);
            let fits = GltfLimits::DEFAULT.with_max_mesh_bytes(6 * 48);
            let model = GltfLoader.load_with_limits(&bytes, &fits).unwrap();
            let mesh = &model.primitives[0].mesh;
            assert_eq!(mesh.topology, PrimitiveTopology::TriangleList);
            assert!(mesh.indices.is_none());
            let output_positions: Vec<[f32; 3]> = mesh
                .read_attribute(VertexSemantic::Position)
                .unwrap()
                .collect();
            assert_eq!(output_positions, order.map(|i| positions[i]));
            let normals: Vec<[f32; 3]> = mesh
                .read_attribute(VertexSemantic::Normal)
                .unwrap()
                .collect();
            assert_eq!(&normals[..3], &[[0.0, 0.0, 1.0]; 3]);
            assert_eq!(&normals[3..], &[[1.0, 0.0, 0.0]; 3]);
            assert_eq!(model.bounds().max, Vec3::ONE);

            let below = fits.with_max_mesh_bytes(6 * 48 - 1);
            assert!(
                matches!(
                    GltfLoader.load_with_limits(&bytes, &below),
                    Err(AssetError::Unsupported(message)) if message.contains("max_mesh_bytes")
                ),
                "mode {mode}"
            );
        }
    }

    #[test]
    fn mirrored_uvs_split_shared_vertices_and_preserve_handedness() {
        let normals = [[0.0, 0.0, 1.0]; 4];
        let uvs = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [1.0, 0.0]];
        for (mode, indices) in [
            (4, &[0, 1, 2, 0, 2, 3][..]),
            (5, &[1, 2, 0, 3][..]),
            (6, &[0, 1, 2, 3][..]),
        ] {
            let bytes = geometry_glb(
                mode,
                &QUAD_POSITIONS,
                Some(&normals),
                Some(&uvs),
                Some(indices),
                true,
            );
            let upper_bound = 7 * 64 + 6 * 4;
            let limits = GltfLimits::DEFAULT.with_max_mesh_bytes(upper_bound);
            let model = GltfLoader.load_with_limits(&bytes, &limits).unwrap();
            let mesh = &model.primitives[0].mesh;
            assert_eq!(mesh.topology, PrimitiveTopology::TriangleList);
            assert_eq!(mesh.vertex_count, 6);
            let faces: Vec<_> = mesh.triangles().collect();
            assert!(faces[0].iter().all(|i| !faces[1].contains(i)));
            let tangents: Vec<[f32; 4]> = mesh
                .read_attribute(VertexSemantic::Tangent)
                .unwrap()
                .collect();
            for i in faces[0] {
                assert_eq!(tangents[i as usize], [1.0, 0.0, 0.0, 1.0]);
            }
            for i in faces[1] {
                assert_eq!(tangents[i as usize], [0.0, 1.0, 0.0, -1.0]);
            }

            let mut reflected = (**mesh).clone();
            reflected
                .transform(&Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0)))
                .unwrap();
            let actual: Vec<[f32; 4]> = reflected
                .read_attribute(VertexSemantic::Tangent)
                .unwrap()
                .collect();
            for ([x, y, z, w], [tx, ty, tz, tw]) in tangents.into_iter().zip(actual) {
                assert_eq!([tx, ty, tz, tw], [-x, y, z, -w]);
            }

            let below = limits.with_max_mesh_bytes(upper_bound - 1);
            assert!(
                matches!(
                    GltfLoader.load_with_limits(&bytes, &below),
                    Err(AssetError::Unsupported(message)) if message.contains("max_mesh_bytes")
                ),
                "mode {mode}"
            );
        }
    }

    #[test]
    fn degenerate_uvs_and_geometry_get_finite_fallback_frames() {
        let normals = [[0.0, 0.0, 1.0]; 4];
        for (positions, uvs) in [
            (QUAD_POSITIONS, [[0.0, 0.0]; 4]),
            (
                [
                    [0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [2.0, 0.0, 0.0],
                    [3.0, 0.0, 0.0],
                ],
                [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [1.0, 0.0]],
            ),
        ] {
            let bytes = geometry_glb(
                4,
                &positions,
                Some(&normals),
                Some(&uvs),
                Some(&[0, 1, 2, 0, 2, 3]),
                true,
            );
            let model = GltfLoader.load(&bytes).unwrap();
            let mesh = &model.primitives[0].mesh;
            assert_eq!(mesh.vertex_count, 4);
            let tangents = mesh
                .read_attribute::<[f32; 4]>(VertexSemantic::Tangent)
                .unwrap();
            for [x, y, z, w] in tangents {
                assert_f32(Vec3::new(x, y, z).length(), 1.0, EPS);
                assert_eq!(z, 0.0);
                assert_eq!(w, 1.0);
            }
        }
        let bytes = geometry_glb(4, &[[0.0; 3]; 3], None, None, None, true);
        let model = GltfLoader.load(&bytes).unwrap();
        let mesh = &model.primitives[0].mesh;
        let normals: Vec<[f32; 3]> = mesh
            .read_attribute(VertexSemantic::Normal)
            .unwrap()
            .collect();
        assert_eq!(normals, [[0.0, 1.0, 0.0]; 3]);
    }

    #[test]
    fn equal_position_vertices_on_existing_uv_seams_stay_distinct() {
        let order = [0, 1, 2, 0, 2, 3];
        let positions = order.map(|i| QUAD_POSITIONS[i]);
        let normals = [[0.0, 0.0, 1.0]; 6];
        // Use very small UV islands to exercise the determinant calculation.
        let uvs = [
            [0.0, 0.0],
            [1e-25, 0.0],
            [1e-25, 1e-25],
            [0.0, 0.0],
            [1e-25, 1e-25],
            [1e-25, 0.0],
        ];
        let bytes = geometry_glb(
            4,
            &positions,
            Some(&normals),
            Some(&uvs),
            Some(&[0, 1, 2, 3, 4, 5]),
            true,
        );
        let model = GltfLoader.load(&bytes).unwrap();
        let mesh = &model.primitives[0].mesh;
        assert_eq!(mesh.vertex_count, 6);
        let tangents: Vec<[f32; 4]> = mesh
            .read_attribute(VertexSemantic::Tangent)
            .unwrap()
            .collect();
        assert_eq!(&tangents[..3], &[[1.0, 0.0, 0.0, 1.0]; 3]);
        assert_eq!(&tangents[3..], &[[0.0, 1.0, 0.0, -1.0]; 3]);
    }

    #[test]
    fn extensions_list() {
        assert_eq!(GltfLoader.extensions(), &["glb", "gltf"]);
        assert!(GltfLoader.supports_extension(".GLB"));
        assert!(!GltfLoader.supports_extension("obj"));
    }
}
