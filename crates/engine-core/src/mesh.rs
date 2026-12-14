//! Generic CPU-side geometry.
//!
//! [`MeshData`] stores interleaved vertex bytes described by a
//! [`VertexLayout`], optional [`Indices`] and a [`PrimitiveTopology`]. The
//! layout is data, not a type: any combination of attributes is possible,
//! including application-defined [`VertexSemantic::Custom`] attributes to
//! which the engine attaches no meaning. A renderer maps the layout 1:1 onto
//! a GPU vertex buffer layout ([`VertexFormat`] names match
//! `wgpu::VertexFormat`).
//!
//! # Standard layout and shader locations
//!
//! [`VertexLayout::standard`] (and the matching [`StandardVertex`] struct)
//! is the layout used by [`primitives`](crate::primitives), the glTF loader
//! and [`MeshBuilder::build_standard`]:
//!
//! | Attribute | Format | Offset | Shader location |
//! |---|---|---|---|
//! | `Position` | `Float32x3` | 0 | [`LOCATION_POSITION`] = 0 |
//! | `Normal` | `Float32x3` | 12 | [`LOCATION_NORMAL`] = 1 |
//! | `TexCoord(0)` | `Float32x2` | 24 | [`LOCATION_TEXCOORD0`] = 2 |
//! | `Color(0)` | `Float32x4` | 32 | [`LOCATION_COLOR0`] = 3 |
//!
//! Stride: 48 bytes. `Tangent` uses [`LOCATION_TANGENT`] = 4 when present.
//! All other semantics must be given an explicit location.

use std::fmt;
use std::mem::size_of;

use bytemuck::{Pod, Zeroable};
use glam::{Mat3, Mat4, Vec2, Vec3};

use crate::bounds::{Aabb, BoundingSphere};

/// Standard shader location of [`VertexSemantic::Position`].
pub const LOCATION_POSITION: u32 = 0;
/// Standard shader location of [`VertexSemantic::Normal`].
pub const LOCATION_NORMAL: u32 = 1;
/// Standard shader location of `VertexSemantic::TexCoord(0)`.
pub const LOCATION_TEXCOORD0: u32 = 2;
/// Standard shader location of `VertexSemantic::Color(0)`.
pub const LOCATION_COLOR0: u32 = 3;
/// Standard shader location of [`VertexSemantic::Tangent`].
pub const LOCATION_TANGENT: u32 = 4;

/// Required alignment, in bytes, of vertex strides and attribute offsets.
pub const VERTEX_ALIGNMENT: u32 = 4;

// ---------------------------------------------------------------------------
// Vertex formats and semantics
// ---------------------------------------------------------------------------

/// The data format of one vertex attribute.
///
/// Variant names are identical to `wgpu::VertexFormat` so a renderer can map
/// them 1:1. `Unorm`/`Snorm` formats are read by shaders as normalised
/// floats, `Uint`/`Sint` formats as integers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VertexFormat {
    /// Four `u8`, read as `vec4<u32>`.
    Uint8x4,
    /// Four `u8`, read as `vec4<f32>` in 0..1.
    Unorm8x4,
    /// Four `i8`, read as `vec4<f32>` in −1..1.
    Snorm8x4,
    /// Two `u16`, read as `vec2<u32>`.
    Uint16x2,
    /// Four `u16`, read as `vec4<u32>`.
    Uint16x4,
    /// Two `i16`, read as `vec2<i32>`.
    Sint16x2,
    /// Four `i16`, read as `vec4<i32>`.
    Sint16x4,
    /// Two `u16`, read as `vec2<f32>` in 0..1.
    Unorm16x2,
    /// Four `u16`, read as `vec4<f32>` in 0..1.
    Unorm16x4,
    /// Two IEEE half floats, read as `vec2<f32>`.
    Float16x2,
    /// Four IEEE half floats, read as `vec4<f32>`.
    Float16x4,
    /// One `f32`.
    Float32,
    /// Two `f32`.
    Float32x2,
    /// Three `f32`.
    Float32x3,
    /// Four `f32`.
    Float32x4,
    /// One `u32`.
    Uint32,
    /// Two `u32`.
    Uint32x2,
    /// Three `u32`.
    Uint32x3,
    /// Four `u32`.
    Uint32x4,
    /// One `i32`.
    Sint32,
    /// Two `i32`.
    Sint32x2,
    /// Three `i32`.
    Sint32x3,
    /// Four `i32`.
    Sint32x4,
}

impl VertexFormat {
    /// Size of one attribute value in bytes.
    pub const fn size(self) -> u32 {
        self.component_size() * self.component_count()
    }

    /// Number of components (1–4).
    pub const fn component_count(self) -> u32 {
        use VertexFormat::*;
        match self {
            Float32 | Uint32 | Sint32 => 1,
            Uint16x2 | Sint16x2 | Unorm16x2 | Float16x2 | Float32x2 | Uint32x2 | Sint32x2 => 2,
            Float32x3 | Uint32x3 | Sint32x3 => 3,
            Uint8x4 | Unorm8x4 | Snorm8x4 | Uint16x4 | Sint16x4 | Unorm16x4 | Float16x4
            | Float32x4 | Uint32x4 | Sint32x4 => 4,
        }
    }

    /// Size of one component in bytes (1, 2 or 4).
    pub const fn component_size(self) -> u32 {
        use VertexFormat::*;
        match self {
            Uint8x4 | Unorm8x4 | Snorm8x4 => 1,
            Uint16x2 | Uint16x4 | Sint16x2 | Sint16x4 | Unorm16x2 | Unorm16x4 | Float16x2
            | Float16x4 => 2,
            Float32 | Float32x2 | Float32x3 | Float32x4 | Uint32 | Uint32x2 | Uint32x3
            | Uint32x4 | Sint32 | Sint32x2 | Sint32x3 | Sint32x4 => 4,
        }
    }
}

/// What a vertex attribute means.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VertexSemantic {
    /// Object-space position. Every mesh must have one, as `Float32x3`.
    Position,
    /// Object-space surface normal.
    Normal,
    /// Tangent `xyz` with handedness in `w` (see
    /// [`MeshData::compute_tangents`]).
    Tangent,
    /// Texture coordinate set `n`.
    TexCoord(u8),
    /// Vertex colour set `n` (linear).
    Color(u8),
    /// An opaque, application-defined attribute identified by `id`. The
    /// engine attaches **no** meaning to it; it only stores, validates and
    /// uploads the bytes so custom shaders can consume them.
    Custom(u16),
}

impl VertexSemantic {
    /// The standard shader location of this semantic, if it has one:
    /// Position = 0, Normal = 1, TexCoord(0) = 2, Color(0) = 3, Tangent = 4.
    pub const fn standard_location(self) -> Option<u32> {
        match self {
            VertexSemantic::Position => Some(LOCATION_POSITION),
            VertexSemantic::Normal => Some(LOCATION_NORMAL),
            VertexSemantic::TexCoord(0) => Some(LOCATION_TEXCOORD0),
            VertexSemantic::Color(0) => Some(LOCATION_COLOR0),
            VertexSemantic::Tangent => Some(LOCATION_TANGENT),
            _ => None,
        }
    }
}

impl fmt::Display for VertexSemantic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            VertexSemantic::Position => f.write_str("Position"),
            VertexSemantic::Normal => f.write_str("Normal"),
            VertexSemantic::Tangent => f.write_str("Tangent"),
            VertexSemantic::TexCoord(n) => write!(f, "TexCoord({n})"),
            VertexSemantic::Color(n) => write!(f, "Color({n})"),
            VertexSemantic::Custom(id) => write!(f, "Custom({id})"),
        }
    }
}

/// One attribute within a [`VertexLayout`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct VertexAttribute {
    /// What the attribute means.
    pub semantic: VertexSemantic,
    /// Data format.
    pub format: VertexFormat,
    /// Byte offset from the start of the vertex.
    pub offset: u32,
    /// Shader input location (`@location(n)` in WGSL).
    pub shader_location: u32,
}

// ---------------------------------------------------------------------------
// Vertex layout
// ---------------------------------------------------------------------------

/// The layout of one interleaved vertex: its attributes and the stride
/// between consecutive vertices.
///
/// Implements `Hash + Eq` so it can key pipeline caches.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct VertexLayout {
    /// The attributes, in declaration order.
    pub attributes: Vec<VertexAttribute>,
    /// Distance in bytes between consecutive vertices.
    pub stride: u32,
}

impl VertexLayout {
    /// Starts building a layout.
    #[inline]
    pub fn builder() -> VertexLayoutBuilder {
        VertexLayoutBuilder::new()
    }

    /// The standard layout (see the [module docs](self)), matching
    /// [`StandardVertex`].
    pub fn standard() -> Self {
        Self {
            attributes: vec![
                VertexAttribute {
                    semantic: VertexSemantic::Position,
                    format: VertexFormat::Float32x3,
                    offset: 0,
                    shader_location: LOCATION_POSITION,
                },
                VertexAttribute {
                    semantic: VertexSemantic::Normal,
                    format: VertexFormat::Float32x3,
                    offset: 12,
                    shader_location: LOCATION_NORMAL,
                },
                VertexAttribute {
                    semantic: VertexSemantic::TexCoord(0),
                    format: VertexFormat::Float32x2,
                    offset: 24,
                    shader_location: LOCATION_TEXCOORD0,
                },
                VertexAttribute {
                    semantic: VertexSemantic::Color(0),
                    format: VertexFormat::Float32x4,
                    offset: 32,
                    shader_location: LOCATION_COLOR0,
                },
            ],
            stride: 48,
        }
    }

    /// Returns `true` if this is exactly [`VertexLayout::standard`].
    pub fn is_standard(&self) -> bool {
        *self == Self::standard()
    }

    /// Finds the attribute with the given semantic.
    pub fn find(&self, semantic: VertexSemantic) -> Option<&VertexAttribute> {
        self.attributes.iter().find(|a| a.semantic == semantic)
    }

    /// Checks that the layout is usable:
    ///
    /// * the stride is non-zero and a multiple of [`VERTEX_ALIGNMENT`];
    /// * every attribute offset is a multiple of [`VERTEX_ALIGNMENT`] and the
    ///   attribute fits within the stride;
    /// * no semantic and no shader location is used twice;
    /// * a `Position` attribute exists and is `Float32x3`.
    pub fn validate(&self) -> Result<(), MeshError> {
        if self.stride == 0 || !self.stride.is_multiple_of(VERTEX_ALIGNMENT) {
            return Err(MeshError::InvalidStride {
                stride: self.stride,
            });
        }
        for (i, attr) in self.attributes.iter().enumerate() {
            if attr.offset % VERTEX_ALIGNMENT != 0 {
                return Err(MeshError::MisalignedAttribute {
                    semantic: attr.semantic,
                    offset: attr.offset,
                });
            }
            let end = u64::from(attr.offset) + u64::from(attr.format.size());
            if end > u64::from(self.stride) {
                return Err(MeshError::AttributeOutOfBounds {
                    semantic: attr.semantic,
                    offset: attr.offset,
                    size: attr.format.size(),
                    stride: self.stride,
                });
            }
            for other in &self.attributes[..i] {
                if other.semantic == attr.semantic {
                    return Err(MeshError::DuplicateSemantic {
                        semantic: attr.semantic,
                    });
                }
                if other.shader_location == attr.shader_location {
                    return Err(MeshError::DuplicateShaderLocation {
                        location: attr.shader_location,
                    });
                }
            }
        }
        match self.find(VertexSemantic::Position) {
            None => Err(MeshError::MissingPosition),
            Some(p) if p.format != VertexFormat::Float32x3 => {
                Err(MeshError::InvalidPositionFormat { format: p.format })
            }
            Some(_) => Ok(()),
        }
    }
}

/// Builds a [`VertexLayout`] by appending attributes at increasing offsets.
///
/// ```
/// use engine_core::{VertexFormat, VertexLayout, VertexSemantic};
///
/// let layout = VertexLayout::builder()
///     .attribute(VertexSemantic::Position, VertexFormat::Float32x3)
///     .attribute(VertexSemantic::Normal, VertexFormat::Float32x3)
///     .attribute_at(VertexSemantic::Custom(1), VertexFormat::Unorm8x4, 7)
///     .build()
///     .unwrap();
/// assert_eq!(layout.stride, 28);
/// assert_eq!(layout.find(VertexSemantic::Custom(1)).unwrap().shader_location, 7);
/// ```
#[derive(Clone, Debug, Default)]
pub struct VertexLayoutBuilder {
    attributes: Vec<VertexAttribute>,
    offset: u32,
    error: Option<MeshError>,
}

impl VertexLayoutBuilder {
    /// Creates an empty builder.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends an attribute at the next offset, using the semantic's
    /// [standard shader location](VertexSemantic::standard_location).
    ///
    /// Semantics without a standard location cause [`VertexLayoutBuilder::build`]
    /// to fail with [`MeshError::NoStandardLocation`]; use
    /// [`VertexLayoutBuilder::attribute_at`] for them.
    #[must_use]
    pub fn attribute(self, semantic: VertexSemantic, format: VertexFormat) -> Self {
        match semantic.standard_location() {
            Some(location) => self.attribute_at(semantic, format, location),
            None => {
                let mut builder = self;
                builder
                    .error
                    .get_or_insert(MeshError::NoStandardLocation { semantic });
                builder
            }
        }
    }

    /// Appends an attribute at the next offset with an explicit shader
    /// location.
    #[must_use]
    pub fn attribute_at(
        mut self,
        semantic: VertexSemantic,
        format: VertexFormat,
        shader_location: u32,
    ) -> Self {
        self.attributes.push(VertexAttribute {
            semantic,
            format,
            offset: self.offset,
            shader_location,
        });
        self.offset = self.offset.saturating_add(format.size());
        self
    }

    /// Finishes the layout (stride = end of the last attribute, rounded up
    /// to [`VERTEX_ALIGNMENT`]) and [validates](VertexLayout::validate) it.
    pub fn build(self) -> Result<VertexLayout, MeshError> {
        if let Some(error) = self.error {
            return Err(error);
        }
        let stride = self
            .offset
            .checked_next_multiple_of(VERTEX_ALIGNMENT)
            .unwrap_or(u32::MAX);
        let layout = VertexLayout {
            attributes: self.attributes,
            stride,
        };
        layout.validate()?;
        Ok(layout)
    }
}

// ---------------------------------------------------------------------------
// Standard vertex
// ---------------------------------------------------------------------------

/// One vertex of the [standard layout](VertexLayout::standard).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct StandardVertex {
    /// Object-space position.
    pub position: [f32; 3],
    /// Object-space unit normal.
    pub normal: [f32; 3],
    /// Texture coordinate (origin top-left, v down).
    pub uv: [f32; 2],
    /// Linear RGBA vertex colour.
    pub color: [f32; 4],
}

impl StandardVertex {
    /// Creates a vertex.
    #[inline]
    pub const fn new(position: [f32; 3], normal: [f32; 3], uv: [f32; 2], color: [f32; 4]) -> Self {
        Self {
            position,
            normal,
            uv,
            color,
        }
    }
}

// ---------------------------------------------------------------------------
// Indices and topology
// ---------------------------------------------------------------------------

/// The element type of an index buffer (names match `wgpu::IndexFormat`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IndexFormat {
    /// 16-bit indices.
    Uint16,
    /// 32-bit indices.
    Uint32,
}

/// Vertex indices, 16- or 32-bit.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Indices {
    /// 16-bit indices (preferred when every index fits).
    U16(Vec<u16>),
    /// 32-bit indices.
    U32(Vec<u32>),
}

impl Indices {
    /// Converts 32-bit indices to 16-bit when every index fits in a `u16`,
    /// halving the index buffer size.
    pub fn from_u32_compact(indices: Vec<u32>) -> Self {
        if indices.iter().all(|&i| i <= u32::from(u16::MAX)) {
            // Every value fits, so the conversion is lossless.
            Indices::U16(indices.into_iter().map(|i| i as u16).collect())
        } else {
            Indices::U32(indices)
        }
    }

    /// Number of indices.
    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Indices::U16(v) => v.len(),
            Indices::U32(v) => v.len(),
        }
    }

    /// Returns `true` if there are no indices.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The index at position `i`, widened to `u32`.
    #[inline]
    pub fn get(&self, i: usize) -> Option<u32> {
        match self {
            Indices::U16(v) => v.get(i).map(|&x| u32::from(x)),
            Indices::U32(v) => v.get(i).copied(),
        }
    }

    /// Iterates over the indices, widened to `u32`.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = u32> + Clone + '_ {
        (0..self.len()).map(move |i| match self {
            Indices::U16(v) => u32::from(v[i]),
            Indices::U32(v) => v[i],
        })
    }

    /// The raw index bytes (native endian), ready for a GPU index buffer.
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        match self {
            Indices::U16(v) => bytemuck::cast_slice(v),
            Indices::U32(v) => bytemuck::cast_slice(v),
        }
    }

    /// The index element format.
    #[inline]
    pub fn format(&self) -> IndexFormat {
        match self {
            Indices::U16(_) => IndexFormat::Uint16,
            Indices::U32(_) => IndexFormat::Uint32,
        }
    }

    fn swap(&mut self, a: usize, b: usize) {
        match self {
            Indices::U16(v) => v.swap(a, b),
            Indices::U32(v) => v.swap(a, b),
        }
    }
}

impl From<Vec<u16>> for Indices {
    fn from(v: Vec<u16>) -> Self {
        Indices::U16(v)
    }
}

impl From<Vec<u32>> for Indices {
    fn from(v: Vec<u32>) -> Self {
        Indices::U32(v)
    }
}

/// How vertices are assembled into primitives (names match
/// `wgpu::PrimitiveTopology`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum PrimitiveTopology {
    /// Each vertex is a point.
    PointList,
    /// Each pair of vertices is a line segment.
    LineList,
    /// Consecutive vertices form a connected polyline.
    LineStrip,
    /// Each triple of vertices is a triangle (the default).
    #[default]
    TriangleList,
    /// Each vertex after the first two forms a triangle with the previous
    /// two (winding alternates so all triangles keep the same facing).
    TriangleStrip,
}

impl PrimitiveTopology {
    /// Returns `true` for triangle lists and strips.
    #[inline]
    pub fn is_triangles(self) -> bool {
        matches!(
            self,
            PrimitiveTopology::TriangleList | PrimitiveTopology::TriangleStrip
        )
    }
}

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// Errors produced when building, validating or editing mesh data.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MeshError {
    /// The layout has no `Position` attribute.
    MissingPosition,
    /// The `Position` attribute is not `Float32x3`.
    InvalidPositionFormat {
        /// The format found.
        format: VertexFormat,
    },
    /// A semantic appears more than once in the layout.
    DuplicateSemantic {
        /// The repeated semantic.
        semantic: VertexSemantic,
    },
    /// A shader location is used by more than one attribute.
    DuplicateShaderLocation {
        /// The repeated location.
        location: u32,
    },
    /// [`VertexLayoutBuilder::attribute`] was used with a semantic that has
    /// no standard location.
    NoStandardLocation {
        /// The semantic lacking a standard location.
        semantic: VertexSemantic,
    },
    /// The stride is zero or not a multiple of [`VERTEX_ALIGNMENT`].
    InvalidStride {
        /// The offending stride.
        stride: u32,
    },
    /// An attribute offset is not a multiple of [`VERTEX_ALIGNMENT`].
    MisalignedAttribute {
        /// The attribute's semantic.
        semantic: VertexSemantic,
        /// The offending offset.
        offset: u32,
    },
    /// An attribute extends past the end of the vertex.
    AttributeOutOfBounds {
        /// The attribute's semantic.
        semantic: VertexSemantic,
        /// Its offset.
        offset: u32,
        /// Its size.
        size: u32,
        /// The layout stride.
        stride: u32,
    },
    /// The mesh has no vertices, or is indexed with no indices.
    EmptyMesh,
    /// The vertex data length does not equal `stride × vertex_count`.
    VertexDataLength {
        /// `stride × vertex_count`.
        expected: usize,
        /// Actual byte length.
        actual: usize,
    },
    /// The vertex data length is not a multiple of the stride.
    VertexDataNotMultipleOfStride {
        /// Byte length of the data.
        len: usize,
        /// The layout stride.
        stride: u32,
    },
    /// More vertices than fit in a `u32`.
    TooManyVertices {
        /// The vertex count.
        count: usize,
    },
    /// An index refers to a vertex that does not exist.
    IndexOutOfRange {
        /// The offending index value.
        index: u32,
        /// Number of vertices in the mesh.
        vertex_count: u32,
    },
    /// The number of elements (indices, or vertices when not indexed) does
    /// not form whole primitives for the topology (e.g. not a multiple of 3
    /// for a triangle list).
    InvalidElementCount {
        /// The topology.
        topology: PrimitiveTopology,
        /// The element count.
        count: usize,
    },
    /// Attribute streams given to [`MeshBuilder`] have different lengths.
    AttributeCountMismatch {
        /// The stream with the wrong length.
        semantic: VertexSemantic,
        /// The vertex count (number of positions).
        expected: usize,
        /// The stream's length.
        actual: usize,
    },
    /// Raw attribute bytes are not a whole number of elements.
    InvalidAttributeData {
        /// The attribute.
        semantic: VertexSemantic,
        /// Byte length provided.
        byte_len: usize,
        /// Size of one element of the attribute's format.
        element_size: u32,
    },
    /// The mesh has no attribute with this semantic.
    MissingAttribute {
        /// The semantic that was requested.
        semantic: VertexSemantic,
    },
    /// An operation requires the attribute in a specific format.
    AttributeFormatMismatch {
        /// The attribute.
        semantic: VertexSemantic,
        /// The required format.
        expected: VertexFormat,
        /// The format in the layout.
        actual: VertexFormat,
    },
    /// The Rust type used to read or write an attribute has a different
    /// size than the attribute's format.
    AttributeSizeMismatch {
        /// The attribute.
        semantic: VertexSemantic,
        /// The attribute's format.
        format: VertexFormat,
        /// `size_of` the Rust type used.
        type_size: usize,
    },
    /// A vertex index passed to an accessor is out of range.
    VertexOutOfRange {
        /// The first vertex index that does not exist.
        index: u64,
        /// Number of vertices in the mesh.
        vertex_count: u32,
    },
    /// The operation does not support the mesh topology.
    UnsupportedTopology {
        /// The operation that was attempted.
        operation: &'static str,
        /// The mesh topology.
        topology: PrimitiveTopology,
    },
    /// [`MeshBuilder::build_standard`] was given an attribute that the
    /// standard layout cannot store.
    NotInStandardLayout {
        /// The attribute.
        semantic: VertexSemantic,
    },
}

impl fmt::Display for MeshError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MeshError::MissingPosition => f.write_str("vertex layout has no Position attribute"),
            MeshError::InvalidPositionFormat { format } => {
                write!(f, "Position attribute must be Float32x3, found {format:?}")
            }
            MeshError::DuplicateSemantic { semantic } => {
                write!(f, "vertex semantic {semantic} appears more than once")
            }
            MeshError::DuplicateShaderLocation { location } => {
                write!(f, "shader location {location} is used by more than one attribute")
            }
            MeshError::NoStandardLocation { semantic } => write!(
                f,
                "vertex semantic {semantic} has no standard shader location; use attribute_at"
            ),
            MeshError::InvalidStride { stride } => write!(
                f,
                "vertex stride {stride} must be non-zero and a multiple of {VERTEX_ALIGNMENT}"
            ),
            MeshError::MisalignedAttribute { semantic, offset } => write!(
                f,
                "attribute {semantic} offset {offset} is not a multiple of {VERTEX_ALIGNMENT}"
            ),
            MeshError::AttributeOutOfBounds {
                semantic,
                offset,
                size,
                stride,
            } => write!(
                f,
                "attribute {semantic} (offset {offset}, size {size}) exceeds the vertex stride {stride}"
            ),
            MeshError::EmptyMesh => f.write_str("mesh has no vertices or no indices"),
            MeshError::VertexDataLength { expected, actual } => write!(
                f,
                "vertex data is {actual} bytes but stride x vertex count is {expected} bytes"
            ),
            MeshError::VertexDataNotMultipleOfStride { len, stride } => write!(
                f,
                "vertex data length {len} is not a multiple of the stride {stride}"
            ),
            MeshError::TooManyVertices { count } => {
                write!(f, "{count} vertices exceed the u32 vertex limit")
            }
            MeshError::IndexOutOfRange {
                index,
                vertex_count,
            } => write!(
                f,
                "index {index} is out of range for a mesh with {vertex_count} vertices"
            ),
            MeshError::InvalidElementCount { topology, count } => write!(
                f,
                "{count} elements do not form whole primitives for topology {topology:?}"
            ),
            MeshError::AttributeCountMismatch {
                semantic,
                expected,
                actual,
            } => write!(
                f,
                "attribute {semantic} has {actual} values but the mesh has {expected} vertices"
            ),
            MeshError::InvalidAttributeData {
                semantic,
                byte_len,
                element_size,
            } => write!(
                f,
                "attribute {semantic} data of {byte_len} bytes is not a multiple of the element size {element_size}"
            ),
            MeshError::MissingAttribute { semantic } => {
                write!(f, "mesh has no {semantic} attribute")
            }
            MeshError::AttributeFormatMismatch {
                semantic,
                expected,
                actual,
            } => write!(
                f,
                "attribute {semantic} must be {expected:?} for this operation, found {actual:?}"
            ),
            MeshError::AttributeSizeMismatch {
                semantic,
                format,
                type_size,
            } => write!(
                f,
                "attribute {semantic} is {format:?} ({} bytes) but the value type is {type_size} bytes",
                format.size()
            ),
            MeshError::VertexOutOfRange {
                index,
                vertex_count,
            } => write!(
                f,
                "vertex {index} is out of range for a mesh with {vertex_count} vertices"
            ),
            MeshError::UnsupportedTopology {
                operation,
                topology,
            } => write!(f, "{operation} does not support topology {topology:?}"),
            MeshError::NotInStandardLayout { semantic } => write!(
                f,
                "attribute {semantic} cannot be stored in the standard vertex layout"
            ),
        }
    }
}

impl std::error::Error for MeshError {}

// ---------------------------------------------------------------------------
// Mesh data
// ---------------------------------------------------------------------------

/// CPU-side geometry: interleaved vertex bytes, optional indices and a
/// topology.
///
/// Fields are public for zero-cost access by renderers; after editing them
/// directly, call [`MeshData::validate`]. Accessors that read through the
/// layout return errors instead of panicking on inconsistent data.
#[derive(Clone, Debug, PartialEq)]
pub struct MeshData {
    /// Describes how each vertex is laid out in `vertex_data`.
    pub layout: VertexLayout,
    /// Interleaved vertex bytes (`layout.stride × vertex_count` bytes,
    /// native endian).
    pub vertex_data: Vec<u8>,
    /// Number of vertices.
    pub vertex_count: u32,
    /// Optional index buffer.
    pub indices: Option<Indices>,
    /// How elements form primitives.
    pub topology: PrimitiveTopology,
}

/// Location of one attribute within each vertex, checked against the stride.
#[derive(Clone, Copy)]
struct AttributeSlot {
    offset: usize,
    size: usize,
    format: VertexFormat,
}

impl MeshData {
    /// Creates a mesh from raw interleaved bytes and validates it. The vertex
    /// count is `vertex_data.len() / layout.stride`.
    pub fn new(
        layout: VertexLayout,
        vertex_data: Vec<u8>,
        indices: Option<Indices>,
        topology: PrimitiveTopology,
    ) -> Result<Self, MeshError> {
        layout.validate()?;
        let stride = layout.stride as usize;
        if !vertex_data.len().is_multiple_of(stride) {
            return Err(MeshError::VertexDataNotMultipleOfStride {
                len: vertex_data.len(),
                stride: layout.stride,
            });
        }
        let count = vertex_data.len() / stride;
        let vertex_count =
            u32::try_from(count).map_err(|_| MeshError::TooManyVertices { count })?;
        let mesh = Self {
            layout,
            vertex_data,
            vertex_count,
            indices,
            topology,
        };
        mesh.validate()?;
        Ok(mesh)
    }

    /// Creates a triangle-list mesh in the [standard
    /// layout](VertexLayout::standard) and validates it.
    pub fn from_standard_vertices(
        vertices: Vec<StandardVertex>,
        indices: Option<Indices>,
    ) -> Result<Self, MeshError> {
        Self::from_standard_vertices_with_topology(
            vertices,
            indices,
            PrimitiveTopology::TriangleList,
        )
    }

    /// Like [`MeshData::from_standard_vertices`] with an explicit topology.
    pub fn from_standard_vertices_with_topology(
        vertices: Vec<StandardVertex>,
        indices: Option<Indices>,
        topology: PrimitiveTopology,
    ) -> Result<Self, MeshError> {
        let vertex_data = bytemuck::cast_slice::<StandardVertex, u8>(&vertices).to_vec();
        Self::new(VertexLayout::standard(), vertex_data, indices, topology)
    }

    /// Builds a standard-layout mesh without validation. Used by the
    /// procedural generators, whose output is validated by tests.
    pub(crate) fn from_standard_unchecked(vertices: &[StandardVertex], indices: Vec<u32>) -> Self {
        Self {
            layout: VertexLayout::standard(),
            vertex_data: bytemuck::cast_slice(vertices).to_vec(),
            vertex_count: vertices.len() as u32,
            indices: Some(Indices::from_u32_compact(indices)),
            topology: PrimitiveTopology::TriangleList,
        }
    }

    /// Checks the mesh for consistency:
    ///
    /// * the layout is [valid](VertexLayout::validate);
    /// * there is at least one vertex (and at least one index if indexed);
    /// * `vertex_data.len() == stride × vertex_count`;
    /// * every index is `< vertex_count`;
    /// * the element count forms whole primitives: a multiple of 3 for
    ///   triangle lists, of 2 for line lists, at least 3 for triangle strips
    ///   and at least 2 for line strips.
    pub fn validate(&self) -> Result<(), MeshError> {
        self.layout.validate()?;
        if self.vertex_count == 0 {
            return Err(MeshError::EmptyMesh);
        }
        let expected = u64::from(self.layout.stride) * u64::from(self.vertex_count);
        if expected != self.vertex_data.len() as u64 {
            return Err(MeshError::VertexDataLength {
                expected: usize::try_from(expected).unwrap_or(usize::MAX),
                actual: self.vertex_data.len(),
            });
        }
        if let Some(indices) = &self.indices {
            if indices.is_empty() {
                return Err(MeshError::EmptyMesh);
            }
            if let Some(index) = indices.iter().find(|&i| i >= self.vertex_count) {
                return Err(MeshError::IndexOutOfRange {
                    index,
                    vertex_count: self.vertex_count,
                });
            }
        }
        let count = self.element_count();
        let whole = match self.topology {
            PrimitiveTopology::PointList => true,
            PrimitiveTopology::LineList => count.is_multiple_of(2),
            PrimitiveTopology::LineStrip => count >= 2,
            PrimitiveTopology::TriangleList => count.is_multiple_of(3),
            PrimitiveTopology::TriangleStrip => count >= 3,
        };
        if !whole {
            return Err(MeshError::InvalidElementCount {
                topology: self.topology,
                count,
            });
        }
        Ok(())
    }

    /// Number of elements the GPU draws: the index count when indexed,
    /// otherwise the vertex count.
    #[inline]
    pub fn element_count(&self) -> usize {
        match &self.indices {
            Some(indices) => indices.len(),
            None => self.vertex_count as usize,
        }
    }

    /// Number of triangles (0 for point and line topologies).
    pub fn triangle_count(&self) -> usize {
        let n = self.element_count();
        match self.topology {
            PrimitiveTopology::TriangleList => n / 3,
            PrimitiveTopology::TriangleStrip => n.saturating_sub(2),
            _ => 0,
        }
    }

    /// Iterates over triangles as vertex-index triples, with strip winding
    /// normalised so every triangle has the facing of the first. Empty for
    /// point and line topologies.
    pub fn triangles(&self) -> impl Iterator<Item = [u32; 3]> + Clone + '_ {
        let strip = self.topology == PrimitiveTopology::TriangleStrip;
        (0..self.triangle_count()).map(move |t| {
            if strip {
                let (a, b, c) = (self.element(t), self.element(t + 1), self.element(t + 2));
                if t % 2 == 0 {
                    [a, b, c]
                } else {
                    [b, a, c]
                }
            } else {
                [
                    self.element(3 * t),
                    self.element(3 * t + 1),
                    self.element(3 * t + 2),
                ]
            }
        })
    }

    /// The vertex index of element `i` (identity when not indexed).
    #[inline]
    fn element(&self, i: usize) -> u32 {
        match &self.indices {
            Some(indices) => indices.get(i).unwrap_or(0),
            None => i as u32,
        }
    }

    /// Iterates over vertex positions. Yields nothing if the layout has no
    /// `Float32x3` position attribute.
    pub fn positions(&self) -> impl Iterator<Item = Vec3> + Clone + '_ {
        let slot = self
            .slot(VertexSemantic::Position)
            .ok()
            .filter(|s| s.format == VertexFormat::Float32x3);
        let (data, offset): (&[u8], usize) = match slot {
            Some(s) => (&self.vertex_data, s.offset),
            None => (&[], 0),
        };
        data.chunks_exact((self.layout.stride as usize).max(1))
            .map(move |v| Vec3::from_array(read_pod::<[f32; 3]>(v, offset)))
    }

    /// The axis-aligned bounds of all vertex positions.
    pub fn bounds(&self) -> Aabb {
        Aabb::from_points(self.positions())
    }

    /// The exact axis-aligned bounds of all vertex positions after
    /// `transform` (an affine matrix), computed from the transformed
    /// positions themselves; `None` if the mesh has no positions.
    ///
    /// Unlike `self.bounds().transformed(transform)`, which encloses the
    /// transformed *box* and grows under rotation, this is the tightest box
    /// around the transformed geometry. It visits every vertex.
    pub fn bounds_transformed(&self, transform: &Mat4) -> Option<Aabb> {
        let bounds = Aabb::from_points(self.positions().map(|p| transform.transform_point3(p)));
        (!bounds.is_empty()).then_some(bounds)
    }

    /// A bounding sphere of all vertex positions (see
    /// [`BoundingSphere::from_points`]).
    pub fn bounding_sphere(&self) -> BoundingSphere {
        BoundingSphere::from_points(self.positions())
    }

    /// Looks up an attribute and checks it fits within the stride.
    fn slot(&self, semantic: VertexSemantic) -> Result<AttributeSlot, MeshError> {
        let attr = self
            .layout
            .find(semantic)
            .ok_or(MeshError::MissingAttribute { semantic })?;
        let (offset, size) = (attr.offset as usize, attr.format.size() as usize);
        if self.layout.stride == 0 || offset + size > self.layout.stride as usize {
            return Err(MeshError::AttributeOutOfBounds {
                semantic,
                offset: attr.offset,
                size: attr.format.size(),
                stride: self.layout.stride,
            });
        }
        Ok(AttributeSlot {
            offset,
            size,
            format: attr.format,
        })
    }

    /// Like [`MeshData::slot`], additionally requiring a specific format.
    fn slot_with_format(
        &self,
        semantic: VertexSemantic,
        expected: VertexFormat,
    ) -> Result<AttributeSlot, MeshError> {
        let slot = self.slot(semantic)?;
        if slot.format != expected {
            return Err(MeshError::AttributeFormatMismatch {
                semantic,
                expected,
                actual: slot.format,
            });
        }
        Ok(slot)
    }

    /// Like [`MeshData::slot`], additionally requiring `size_of::<T>()` to
    /// equal the format size.
    fn slot_for_type<T>(&self, semantic: VertexSemantic) -> Result<AttributeSlot, MeshError> {
        let slot = self.slot(semantic)?;
        if slot.size != size_of::<T>() {
            return Err(MeshError::AttributeSizeMismatch {
                semantic,
                format: slot.format,
                type_size: size_of::<T>(),
            });
        }
        Ok(slot)
    }

    /// Iterates over the raw bytes of one attribute, one slice per vertex.
    pub fn attribute_bytes(
        &self,
        semantic: VertexSemantic,
    ) -> Result<impl ExactSizeIterator<Item = &[u8]> + '_, MeshError> {
        let slot = self.slot(semantic)?;
        Ok(self
            .vertex_data
            .chunks_exact(self.layout.stride as usize)
            .map(move |v| &v[slot.offset..slot.offset + slot.size]))
    }

    /// Reads one attribute of every vertex as `T`, which must have the same
    /// size as the attribute format (e.g. `[f32; 3]` for `Float32x3`,
    /// `[u8; 4]` for `Unorm8x4`). Unaligned data is handled.
    pub fn read_attribute<T: Pod>(
        &self,
        semantic: VertexSemantic,
    ) -> Result<impl ExactSizeIterator<Item = T> + '_, MeshError> {
        let slot = self.slot_for_type::<T>(semantic)?;
        Ok(self
            .vertex_data
            .chunks_exact(self.layout.stride as usize)
            .map(move |v| read_pod::<T>(v, slot.offset)))
    }

    /// Overwrites one attribute for the consecutive vertices starting at
    /// `first_vertex` with `values` (for dynamic geometry updates). `T` must
    /// have the same size as the attribute format.
    pub fn write_attribute<T: Pod>(
        &mut self,
        semantic: VertexSemantic,
        first_vertex: u32,
        values: &[T],
    ) -> Result<(), MeshError> {
        let slot = self.slot_for_type::<T>(semantic)?;
        if values.is_empty() {
            return Ok(());
        }
        let end = u64::from(first_vertex) + values.len() as u64;
        if end > u64::from(self.vertex_count) {
            return Err(MeshError::VertexOutOfRange {
                index: end - 1,
                vertex_count: self.vertex_count,
            });
        }
        let stride = self.layout.stride as usize;
        let start = first_vertex as usize * stride;
        let available = self.vertex_data.len().saturating_sub(start) / stride;
        if available < values.len() {
            return Err(MeshError::VertexDataLength {
                expected: stride * self.vertex_count as usize,
                actual: self.vertex_data.len(),
            });
        }
        for (vertex, value) in self.vertex_data[start..]
            .chunks_exact_mut(stride)
            .zip(values)
        {
            vertex[slot.offset..slot.offset + slot.size].copy_from_slice(bytemuck::bytes_of(value));
        }
        Ok(())
    }

    /// Sets the position of vertex `index`.
    pub fn set_position(&mut self, index: u32, position: Vec3) -> Result<(), MeshError> {
        self.slot_with_format(VertexSemantic::Position, VertexFormat::Float32x3)?;
        self.write_attribute(VertexSemantic::Position, index, &[position.to_array()])
    }

    /// Reads all `Float32x3` positions into a vector, validating the mesh
    /// first so triangle indices can be used safely.
    fn checked_positions(&self) -> Result<Vec<Vec3>, MeshError> {
        self.validate()?;
        self.slot_with_format(VertexSemantic::Position, VertexFormat::Float32x3)?;
        Ok(self.positions().collect())
    }

    /// Replaces the normals with per-face (flat) normals.
    ///
    /// Requires a `TriangleList` mesh with `Float32x3` position and normal
    /// attributes. Indexed meshes are first *unwelded*: every triangle gets
    /// its own three vertices and the index buffer is removed, because a
    /// shared vertex cannot carry different normals for different faces.
    /// Degenerate triangles get a +Y normal.
    pub fn compute_flat_normals(&mut self) -> Result<(), MeshError> {
        if self.topology != PrimitiveTopology::TriangleList {
            return Err(MeshError::UnsupportedTopology {
                operation: "compute_flat_normals",
                topology: self.topology,
            });
        }
        let positions = self.checked_positions()?;
        self.slot_with_format(VertexSemantic::Normal, VertexFormat::Float32x3)?;
        // One normal per element, in element order. After unwelding, element
        // `i` is vertex `i`, so the list maps 1:1 onto the new vertices.
        let normals: Vec<[f32; 3]> = self
            .triangles()
            .flat_map(|tri| {
                let [a, b, c] = tri.map(|i| positions[i as usize]);
                let n = (b - a).cross(c - a).normalize_or(Vec3::Y).to_array();
                [n, n, n]
            })
            .collect();
        if self.indices.is_some() {
            self.unweld();
        }
        self.write_attribute(VertexSemantic::Normal, 0, &normals)
    }

    /// Replaces the normals with smooth, area-weighted vertex normals.
    ///
    /// Requires a triangle topology with `Float32x3` position and normal
    /// attributes. Only vertices shared through the index buffer are
    /// smoothed; duplicated vertices (e.g. at UV seams) are treated
    /// independently. Vertices not used by any non-degenerate triangle get
    /// a +Y normal.
    pub fn compute_smooth_normals(&mut self) -> Result<(), MeshError> {
        if !self.topology.is_triangles() {
            return Err(MeshError::UnsupportedTopology {
                operation: "compute_smooth_normals",
                topology: self.topology,
            });
        }
        let positions = self.checked_positions()?;
        self.slot_with_format(VertexSemantic::Normal, VertexFormat::Float32x3)?;
        let mut accum = vec![Vec3::ZERO; positions.len()];
        for tri in self.triangles() {
            let [a, b, c] = tri.map(|i| positions[i as usize]);
            let face = (b - a).cross(c - a);
            for i in tri {
                accum[i as usize] += face;
            }
        }
        let normals: Vec<[f32; 3]> = accum
            .into_iter()
            .map(|n| n.normalize_or(Vec3::Y).to_array())
            .collect();
        self.write_attribute(VertexSemantic::Normal, 0, &normals)
    }

    /// Computes per-vertex tangents for normal mapping.
    ///
    /// Requires a triangle topology and `Position: Float32x3`,
    /// `Normal: Float32x3`, `TexCoord(0): Float32x2` and `Tangent: Float32x4`
    /// attributes. Per-triangle tangents (direction of increasing u) and
    /// bitangents (direction of increasing v) are accumulated per vertex,
    /// then the tangent is orthogonalised against the normal (Gram–Schmidt).
    /// The `w` component (±1) is chosen so that
    /// `cross(normal, tangent.xyz) * w` points towards increasing v. Vertices
    /// without usable UVs get an arbitrary tangent perpendicular to the
    /// normal and `w = 1`.
    pub fn compute_tangents(&mut self) -> Result<(), MeshError> {
        if !self.topology.is_triangles() {
            return Err(MeshError::UnsupportedTopology {
                operation: "compute_tangents",
                topology: self.topology,
            });
        }
        let positions = self.checked_positions()?;
        self.slot_with_format(VertexSemantic::Normal, VertexFormat::Float32x3)?;
        self.slot_with_format(VertexSemantic::TexCoord(0), VertexFormat::Float32x2)?;
        self.slot_with_format(VertexSemantic::Tangent, VertexFormat::Float32x4)?;
        let normals: Vec<Vec3> = self
            .read_attribute::<[f32; 3]>(VertexSemantic::Normal)?
            .map(Vec3::from_array)
            .collect();
        let uvs: Vec<Vec2> = self
            .read_attribute::<[f32; 2]>(VertexSemantic::TexCoord(0))?
            .map(Vec2::from_array)
            .collect();

        let mut tangents = vec![Vec3::ZERO; positions.len()];
        let mut bitangents = vec![Vec3::ZERO; positions.len()];
        for tri in self.triangles() {
            let [i0, i1, i2] = tri.map(|i| i as usize);
            let e1 = positions[i1] - positions[i0];
            let e2 = positions[i2] - positions[i0];
            let d1 = uvs[i1] - uvs[i0];
            let d2 = uvs[i2] - uvs[i0];
            let det = d1.x * d2.y - d2.x * d1.y;
            if det.abs() <= f32::EPSILON {
                continue;
            }
            let r = 1.0 / det;
            let t = (e1 * d2.y - e2 * d1.y) * r;
            let b = (e2 * d1.x - e1 * d2.x) * r;
            for i in [i0, i1, i2] {
                tangents[i] += t;
                bitangents[i] += b;
            }
        }
        let out: Vec<[f32; 4]> = normals
            .iter()
            .zip(tangents.iter().zip(&bitangents))
            .map(|(&n, (&t, &b))| {
                let n = n.normalize_or(Vec3::Y);
                let tangent = (t - n * n.dot(t))
                    .try_normalize()
                    .unwrap_or_else(|| n.any_orthonormal_vector());
                let w = if n.cross(tangent).dot(b) < 0.0 {
                    -1.0
                } else {
                    1.0
                };
                tangent.extend(w).to_array()
            })
            .collect();
        self.write_attribute(VertexSemantic::Tangent, 0, &out)
    }

    /// Reverses the winding of every triangle (front faces become back
    /// faces). Normals are not changed. No-op for points and lines;
    /// triangle strips are not supported.
    pub fn flip_winding(&mut self) -> Result<(), MeshError> {
        match self.topology {
            PrimitiveTopology::PointList
            | PrimitiveTopology::LineList
            | PrimitiveTopology::LineStrip => Ok(()),
            PrimitiveTopology::TriangleStrip => Err(MeshError::UnsupportedTopology {
                operation: "flip_winding",
                topology: self.topology,
            }),
            PrimitiveTopology::TriangleList => {
                self.validate()?;
                let triangles = self.triangle_count();
                match &mut self.indices {
                    Some(indices) => {
                        for t in 0..triangles {
                            indices.swap(3 * t + 1, 3 * t + 2);
                        }
                    }
                    None => {
                        let stride = self.layout.stride as usize;
                        for tri in self.vertex_data.chunks_exact_mut(3 * stride) {
                            let (_, rest) = tri.split_at_mut(stride);
                            let (b, c) = rest.split_at_mut(stride);
                            b.swap_with_slice(c);
                        }
                    }
                }
                Ok(())
            }
        }
    }

    /// Applies an affine transform to the geometry in place (e.g. a
    /// [`conversion_matrix`](crate::coords::conversion_matrix) or a baked
    /// node transform).
    ///
    /// Positions are transformed as points, `Float32x3` normals with the
    /// normal matrix (and re-normalised), and `Float32x4` tangents with the
    /// upper 3×3 (re-normalised). If the matrix mirrors geometry (negative
    /// determinant), triangle winding is reversed and tangent handedness
    /// flipped so front faces and tangent frames stay correct. Attributes in
    /// other formats are left unchanged. Triangle strips cannot be mirrored.
    pub fn transform(&mut self, matrix: &Mat4) -> Result<(), MeshError> {
        let positions = self.checked_positions()?;
        let linear = Mat3::from_mat4(*matrix);
        let mirrored = linear.determinant() < 0.0;
        if mirrored && self.topology == PrimitiveTopology::TriangleStrip {
            return Err(MeshError::UnsupportedTopology {
                operation: "transform (mirroring)",
                topology: self.topology,
            });
        }
        let new_positions: Vec<[f32; 3]> = positions
            .iter()
            .map(|&p| matrix.transform_point3(p).to_array())
            .collect();
        self.write_attribute(VertexSemantic::Position, 0, &new_positions)?;

        if self
            .slot_with_format(VertexSemantic::Normal, VertexFormat::Float32x3)
            .is_ok()
        {
            let normal_matrix = crate::transform::normal_matrix(matrix);
            let normals: Vec<[f32; 3]> = self
                .read_attribute::<[f32; 3]>(VertexSemantic::Normal)?
                .map(|n| {
                    (normal_matrix * Vec3::from_array(n))
                        .normalize_or_zero()
                        .to_array()
                })
                .collect();
            self.write_attribute(VertexSemantic::Normal, 0, &normals)?;
        }
        if self
            .slot_with_format(VertexSemantic::Tangent, VertexFormat::Float32x4)
            .is_ok()
        {
            let sign = if mirrored { -1.0 } else { 1.0 };
            let tangents: Vec<[f32; 4]> = self
                .read_attribute::<[f32; 4]>(VertexSemantic::Tangent)?
                .map(|[x, y, z, w]| {
                    let t = (linear * Vec3::new(x, y, z)).normalize_or_zero();
                    t.extend(w * sign).to_array()
                })
                .collect();
            self.write_attribute(VertexSemantic::Tangent, 0, &tangents)?;
        }
        if mirrored {
            self.flip_winding()?;
        }
        Ok(())
    }

    /// Duplicates vertices so that every element has its own vertex, then
    /// drops the index buffer. Assumes a validated mesh.
    fn unweld(&mut self) {
        let Some(indices) = self.indices.take() else {
            return;
        };
        let stride = self.layout.stride as usize;
        let mut data = Vec::with_capacity(indices.len() * stride);
        for i in indices.iter() {
            let start = i as usize * stride;
            data.extend_from_slice(&self.vertex_data[start..start + stride]);
        }
        self.vertex_data = data;
        // `validate` guarantees indices.len() fits the original u32 range of
        // index buffers produced by this crate; saturate defensively.
        self.vertex_count = u32::try_from(indices.len()).unwrap_or(u32::MAX);
    }
}

/// Reads a `T` from `bytes[offset..]` (unaligned). The caller guarantees the
/// range is in bounds (checked via `AttributeSlot`).
#[inline]
fn read_pod<T: Pod>(bytes: &[u8], offset: usize) -> T {
    bytemuck::pod_read_unaligned(&bytes[offset..offset + size_of::<T>()])
}

// ---------------------------------------------------------------------------
// Mesh builder
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct CustomStream {
    id: u16,
    format: VertexFormat,
    shader_location: u32,
    bytes: Vec<u8>,
}

/// Builds a [`MeshData`] from separate attribute streams, interleaving them.
///
/// ```
/// use engine_core::{MeshBuilder, VertexFormat, VertexSemantic};
///
/// let mesh = MeshBuilder::new()
///     .positions(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
///     .custom(1, VertexFormat::Float32, 8, bytemuck::cast_slice(&[0.0f32, 0.5, 1.0]))
///     .indices_u16(&[0, 1, 2])
///     .build()
///     .unwrap();
/// assert_eq!(mesh.vertex_count, 3);
/// assert_eq!(mesh.layout.stride, 16);
/// assert!(mesh.layout.find(VertexSemantic::Custom(1)).is_some());
/// ```
#[derive(Clone, Debug, Default)]
pub struct MeshBuilder {
    positions: Option<Vec<[f32; 3]>>,
    normals: Option<Vec<[f32; 3]>>,
    uvs: Option<Vec<[f32; 2]>>,
    colors: Option<Vec<[f32; 4]>>,
    tangents: Option<Vec<[f32; 4]>>,
    custom: Vec<CustomStream>,
    indices: Option<Indices>,
    topology: PrimitiveTopology,
}

impl MeshBuilder {
    /// Creates an empty builder (triangle-list topology).
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets vertex positions (required). Their count defines the vertex
    /// count.
    #[must_use]
    pub fn positions(mut self, positions: &[[f32; 3]]) -> Self {
        self.positions = Some(positions.to_vec());
        self
    }

    /// Sets vertex normals (`Float32x3`, location 1).
    #[must_use]
    pub fn normals(mut self, normals: &[[f32; 3]]) -> Self {
        self.normals = Some(normals.to_vec());
        self
    }

    /// Sets texture coordinates set 0 (`Float32x2`, location 2).
    #[must_use]
    pub fn uvs(mut self, uvs: &[[f32; 2]]) -> Self {
        self.uvs = Some(uvs.to_vec());
        self
    }

    /// Sets linear vertex colours set 0 (`Float32x4`, location 3).
    #[must_use]
    pub fn colors(mut self, colors: &[[f32; 4]]) -> Self {
        self.colors = Some(colors.to_vec());
        self
    }

    /// Sets tangents (`Float32x4`, location 4).
    #[must_use]
    pub fn tangents(mut self, tangents: &[[f32; 4]]) -> Self {
        self.tangents = Some(tangents.to_vec());
        self
    }

    /// Adds an opaque application-defined attribute
    /// ([`VertexSemantic::Custom`]`(id)`) from raw bytes: one element of
    /// `format` per vertex, tightly packed, at the given shader location.
    /// The bytes are copied verbatim.
    #[must_use]
    pub fn custom(
        mut self,
        id: u16,
        format: VertexFormat,
        shader_location: u32,
        bytes: &[u8],
    ) -> Self {
        self.custom.push(CustomStream {
            id,
            format,
            shader_location,
            bytes: bytes.to_vec(),
        });
        self
    }

    /// Sets the index buffer.
    #[must_use]
    pub fn indices(mut self, indices: Indices) -> Self {
        self.indices = Some(indices);
        self
    }

    /// Sets 16-bit indices.
    #[must_use]
    pub fn indices_u16(self, indices: &[u16]) -> Self {
        self.indices(Indices::U16(indices.to_vec()))
    }

    /// Sets 32-bit indices.
    #[must_use]
    pub fn indices_u32(self, indices: &[u32]) -> Self {
        self.indices(Indices::U32(indices.to_vec()))
    }

    /// Sets the primitive topology (default: triangle list).
    #[must_use]
    pub fn topology(mut self, topology: PrimitiveTopology) -> Self {
        self.topology = topology;
        self
    }

    /// Checks that every provided stream has one element per position and
    /// returns the vertex count.
    fn check_counts(&self) -> Result<usize, MeshError> {
        let n = self
            .positions
            .as_ref()
            .ok_or(MeshError::MissingPosition)?
            .len();
        let check = |semantic, len: Option<usize>| match len {
            Some(actual) if actual != n => Err(MeshError::AttributeCountMismatch {
                semantic,
                expected: n,
                actual,
            }),
            _ => Ok(()),
        };
        check(VertexSemantic::Normal, self.normals.as_ref().map(Vec::len))?;
        check(VertexSemantic::TexCoord(0), self.uvs.as_ref().map(Vec::len))?;
        check(VertexSemantic::Color(0), self.colors.as_ref().map(Vec::len))?;
        check(
            VertexSemantic::Tangent,
            self.tangents.as_ref().map(Vec::len),
        )?;
        for stream in &self.custom {
            let semantic = VertexSemantic::Custom(stream.id);
            let size = stream.format.size() as usize;
            if stream.bytes.len() % size != 0 {
                return Err(MeshError::InvalidAttributeData {
                    semantic,
                    byte_len: stream.bytes.len(),
                    element_size: stream.format.size(),
                });
            }
            check(semantic, Some(stream.bytes.len() / size))?;
        }
        Ok(n)
    }

    /// Interleaves the streams into a mesh whose layout contains exactly the
    /// provided attributes, in the order position, normal, uv, colour,
    /// tangent, then custom attributes (in insertion order). Standard
    /// semantics use their standard shader locations.
    pub fn build(self) -> Result<MeshData, MeshError> {
        let n = self.check_counts()?;
        let mut builder =
            VertexLayout::builder().attribute(VertexSemantic::Position, VertexFormat::Float32x3);
        if self.normals.is_some() {
            builder = builder.attribute(VertexSemantic::Normal, VertexFormat::Float32x3);
        }
        if self.uvs.is_some() {
            builder = builder.attribute(VertexSemantic::TexCoord(0), VertexFormat::Float32x2);
        }
        if self.colors.is_some() {
            builder = builder.attribute(VertexSemantic::Color(0), VertexFormat::Float32x4);
        }
        if self.tangents.is_some() {
            builder = builder.attribute(VertexSemantic::Tangent, VertexFormat::Float32x4);
        }
        for stream in &self.custom {
            builder = builder.attribute_at(
                VertexSemantic::Custom(stream.id),
                stream.format,
                stream.shader_location,
            );
        }
        let layout = builder.build()?;
        let stride = layout.stride as usize;
        let len = stride
            .checked_mul(n)
            .ok_or(MeshError::TooManyVertices { count: n })?;
        let mut data = vec![0u8; len];

        let mut write = |semantic: VertexSemantic, bytes: &[u8]| {
            if let Some(attr) = layout.find(semantic) {
                let (offset, size) = (attr.offset as usize, attr.format.size() as usize);
                for (vertex, value) in data.chunks_exact_mut(stride).zip(bytes.chunks_exact(size)) {
                    vertex[offset..offset + size].copy_from_slice(value);
                }
            }
        };
        if let Some(p) = &self.positions {
            write(VertexSemantic::Position, bytemuck::cast_slice(p));
        }
        if let Some(v) = &self.normals {
            write(VertexSemantic::Normal, bytemuck::cast_slice(v));
        }
        if let Some(v) = &self.uvs {
            write(VertexSemantic::TexCoord(0), bytemuck::cast_slice(v));
        }
        if let Some(v) = &self.colors {
            write(VertexSemantic::Color(0), bytemuck::cast_slice(v));
        }
        if let Some(v) = &self.tangents {
            write(VertexSemantic::Tangent, bytemuck::cast_slice(v));
        }
        for stream in &self.custom {
            write(VertexSemantic::Custom(stream.id), &stream.bytes);
        }
        MeshData::new(layout, data, self.indices, self.topology)
    }

    /// Builds a mesh in the [standard layout](VertexLayout::standard),
    /// filling missing attributes with defaults:
    ///
    /// * normals — computed for triangle topologies (smooth, area-weighted
    ///   normals for indexed meshes; this equals flat normals for
    ///   non-indexed triangle lists), otherwise +Y;
    /// * texture coordinates — `(0, 0)`;
    /// * colours — opaque white.
    ///
    /// Tangents and custom attributes cannot be stored in the standard layout
    /// and cause [`MeshError::NotInStandardLayout`].
    pub fn build_standard(self) -> Result<MeshData, MeshError> {
        if self.tangents.is_some() {
            return Err(MeshError::NotInStandardLayout {
                semantic: VertexSemantic::Tangent,
            });
        }
        if let Some(stream) = self.custom.first() {
            return Err(MeshError::NotInStandardLayout {
                semantic: VertexSemantic::Custom(stream.id),
            });
        }
        let n = self.check_counts()?;
        let positions = self.positions.as_deref().unwrap_or_default();
        let vertices: Vec<StandardVertex> = (0..n)
            .map(|i| StandardVertex {
                position: positions[i],
                normal: self.normals.as_ref().map_or([0.0, 1.0, 0.0], |v| v[i]),
                uv: self.uvs.as_ref().map_or([0.0, 0.0], |v| v[i]),
                color: self.colors.as_ref().map_or([1.0; 4], |v| v[i]),
            })
            .collect();
        let mut mesh =
            MeshData::from_standard_vertices_with_topology(vertices, self.indices, self.topology)?;
        if self.normals.is_none() && mesh.topology.is_triangles() {
            mesh.compute_smooth_normals()?;
        }
        Ok(mesh)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::*;
    use std::mem::offset_of;

    fn triangle_builder() -> MeshBuilder {
        MeshBuilder::new().positions(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    }

    fn quad_positions() -> [[f32; 3]; 4] {
        [
            [-1.0, -1.0, 0.0],
            [1.0, -1.0, 0.0],
            [1.0, 1.0, 0.0],
            [-1.0, 1.0, 0.0],
        ]
    }

    fn position_only_layout(stride: u32) -> VertexLayout {
        VertexLayout {
            attributes: vec![VertexAttribute {
                semantic: VertexSemantic::Position,
                format: VertexFormat::Float32x3,
                offset: 0,
                shader_location: 0,
            }],
            stride,
        }
    }

    #[test]
    fn vertex_format_sizes() {
        use VertexFormat::*;
        let table = [
            (Uint8x4, 4, 4),
            (Unorm8x4, 4, 4),
            (Snorm8x4, 4, 4),
            (Uint16x2, 4, 2),
            (Uint16x4, 8, 4),
            (Sint16x2, 4, 2),
            (Sint16x4, 8, 4),
            (Unorm16x2, 4, 2),
            (Unorm16x4, 8, 4),
            (Float16x2, 4, 2),
            (Float16x4, 8, 4),
            (Float32, 4, 1),
            (Float32x2, 8, 2),
            (Float32x3, 12, 3),
            (Float32x4, 16, 4),
            (Uint32, 4, 1),
            (Uint32x2, 8, 2),
            (Uint32x3, 12, 3),
            (Uint32x4, 16, 4),
            (Sint32, 4, 1),
            (Sint32x2, 8, 2),
            (Sint32x3, 12, 3),
            (Sint32x4, 16, 4),
        ];
        for (format, size, count) in table {
            assert_eq!(format.size(), size, "{format:?}");
            assert_eq!(format.component_count(), count, "{format:?}");
            assert_eq!(format.size() % VERTEX_ALIGNMENT, 0);
        }
    }

    #[test]
    fn standard_locations() {
        assert_eq!(VertexSemantic::Position.standard_location(), Some(0));
        assert_eq!(VertexSemantic::Normal.standard_location(), Some(1));
        assert_eq!(VertexSemantic::TexCoord(0).standard_location(), Some(2));
        assert_eq!(VertexSemantic::Color(0).standard_location(), Some(3));
        assert_eq!(VertexSemantic::Tangent.standard_location(), Some(4));
        assert_eq!(VertexSemantic::TexCoord(1).standard_location(), None);
        assert_eq!(VertexSemantic::Color(1).standard_location(), None);
        assert_eq!(VertexSemantic::Custom(0).standard_location(), None);
    }

    #[test]
    fn standard_layout_matches_standard_vertex() {
        let layout = VertexLayout::standard();
        assert!(layout.validate().is_ok());
        assert!(layout.is_standard());
        assert_eq!(layout.stride as usize, size_of::<StandardVertex>());
        assert_eq!(layout.stride, 48);
        let offset = |s| layout.find(s).unwrap().offset as usize;
        assert_eq!(
            offset(VertexSemantic::Position),
            offset_of!(StandardVertex, position)
        );
        assert_eq!(
            offset(VertexSemantic::Normal),
            offset_of!(StandardVertex, normal)
        );
        assert_eq!(
            offset(VertexSemantic::TexCoord(0)),
            offset_of!(StandardVertex, uv)
        );
        assert_eq!(
            offset(VertexSemantic::Color(0)),
            offset_of!(StandardVertex, color)
        );
        // The builder produces the same layout.
        let built = VertexLayout::builder()
            .attribute(VertexSemantic::Position, VertexFormat::Float32x3)
            .attribute(VertexSemantic::Normal, VertexFormat::Float32x3)
            .attribute(VertexSemantic::TexCoord(0), VertexFormat::Float32x2)
            .attribute(VertexSemantic::Color(0), VertexFormat::Float32x4)
            .build()
            .unwrap();
        assert_eq!(built, layout);
    }

    #[test]
    fn layout_hash_eq_for_cache_keys() {
        use std::collections::HashSet;
        let mut set = HashSet::new();
        set.insert(VertexLayout::standard());
        set.insert(VertexLayout::standard());
        set.insert(position_only_layout(12));
        assert_eq!(set.len(), 2);
    }

    #[test]
    fn builder_errors() {
        let err = VertexLayout::builder()
            .attribute(VertexSemantic::Position, VertexFormat::Float32x3)
            .attribute(VertexSemantic::TexCoord(1), VertexFormat::Float32x2)
            .build();
        assert_eq!(
            err,
            Err(MeshError::NoStandardLocation {
                semantic: VertexSemantic::TexCoord(1)
            })
        );
        let ok = VertexLayout::builder()
            .attribute(VertexSemantic::Position, VertexFormat::Float32x3)
            .attribute_at(VertexSemantic::TexCoord(1), VertexFormat::Float32x2, 5)
            .build()
            .unwrap();
        assert_eq!(ok.find(VertexSemantic::TexCoord(1)).unwrap().offset, 12);
        assert_eq!(ok.stride, 20);
    }

    #[test]
    fn layout_validation_errors() {
        assert_eq!(
            VertexLayout {
                attributes: vec![],
                stride: 12
            }
            .validate(),
            Err(MeshError::MissingPosition)
        );
        assert_eq!(
            position_only_layout(0).validate(),
            Err(MeshError::InvalidStride { stride: 0 })
        );
        assert_eq!(
            position_only_layout(14).validate(),
            Err(MeshError::InvalidStride { stride: 14 })
        );
        assert_eq!(
            position_only_layout(8).validate(),
            Err(MeshError::AttributeOutOfBounds {
                semantic: VertexSemantic::Position,
                offset: 0,
                size: 12,
                stride: 8
            })
        );
        let mut misaligned = position_only_layout(20);
        misaligned.attributes[0].offset = 2;
        assert_eq!(
            misaligned.validate(),
            Err(MeshError::MisalignedAttribute {
                semantic: VertexSemantic::Position,
                offset: 2
            })
        );
        let mut wrong_format = position_only_layout(16);
        wrong_format.attributes[0].format = VertexFormat::Float32x4;
        assert_eq!(
            wrong_format.validate(),
            Err(MeshError::InvalidPositionFormat {
                format: VertexFormat::Float32x4
            })
        );
        let mut dup_semantic = VertexLayout::standard();
        dup_semantic.attributes[1].semantic = VertexSemantic::Position;
        assert_eq!(
            dup_semantic.validate(),
            Err(MeshError::DuplicateSemantic {
                semantic: VertexSemantic::Position
            })
        );
        let mut dup_location = VertexLayout::standard();
        dup_location.attributes[3].shader_location = 1;
        assert_eq!(
            dup_location.validate(),
            Err(MeshError::DuplicateShaderLocation { location: 1 })
        );
    }

    #[test]
    fn mesh_validation_errors() {
        let layout = VertexLayout::standard();
        let one_triangle = vec![StandardVertex::zeroed(); 3];

        assert_eq!(
            MeshData::from_standard_vertices(vec![], None),
            Err(MeshError::EmptyMesh)
        );
        assert_eq!(
            MeshData::from_standard_vertices(one_triangle.clone(), Some(Indices::U16(vec![]))),
            Err(MeshError::EmptyMesh)
        );
        assert_eq!(
            MeshData::new(
                layout.clone(),
                vec![0; 50],
                None,
                PrimitiveTopology::TriangleList
            ),
            Err(MeshError::VertexDataNotMultipleOfStride {
                len: 50,
                stride: 48
            })
        );
        assert_eq!(
            MeshData::from_standard_vertices(
                one_triangle.clone(),
                Some(Indices::U32(vec![0, 1, 3]))
            ),
            Err(MeshError::IndexOutOfRange {
                index: 3,
                vertex_count: 3
            })
        );
        assert_eq!(
            MeshData::from_standard_vertices(
                one_triangle.clone(),
                Some(Indices::U16(vec![0, 1, 2, 0]))
            ),
            Err(MeshError::InvalidElementCount {
                topology: PrimitiveTopology::TriangleList,
                count: 4
            })
        );
        assert_eq!(
            MeshData::from_standard_vertices(vec![StandardVertex::zeroed(); 4], None),
            Err(MeshError::InvalidElementCount {
                topology: PrimitiveTopology::TriangleList,
                count: 4
            })
        );
        assert_eq!(
            MeshData::from_standard_vertices_with_topology(
                one_triangle.clone(),
                None,
                PrimitiveTopology::LineList
            ),
            Err(MeshError::InvalidElementCount {
                topology: PrimitiveTopology::LineList,
                count: 3
            })
        );
        assert_eq!(
            MeshData::from_standard_vertices_with_topology(
                vec![StandardVertex::zeroed(); 2],
                None,
                PrimitiveTopology::TriangleStrip
            ),
            Err(MeshError::InvalidElementCount {
                topology: PrimitiveTopology::TriangleStrip,
                count: 2
            })
        );
        assert_eq!(
            MeshData::from_standard_vertices_with_topology(
                vec![StandardVertex::zeroed(); 1],
                None,
                PrimitiveTopology::LineStrip
            ),
            Err(MeshError::InvalidElementCount {
                topology: PrimitiveTopology::LineStrip,
                count: 1
            })
        );
        // Inconsistent public fields.
        let mut mesh = MeshData::from_standard_vertices(one_triangle, None).unwrap();
        mesh.vertex_count = 6;
        assert_eq!(
            mesh.validate(),
            Err(MeshError::VertexDataLength {
                expected: 288,
                actual: 144
            })
        );
        mesh.vertex_count = 3;
        mesh.layout.stride = 0;
        assert_eq!(mesh.validate(), Err(MeshError::InvalidStride { stride: 0 }));
        // Points need no particular count.
        assert!(MeshData::from_standard_vertices_with_topology(
            vec![StandardVertex::zeroed(); 5],
            None,
            PrimitiveTopology::PointList
        )
        .is_ok());
    }

    #[test]
    fn builder_stream_errors() {
        assert_eq!(MeshBuilder::new().build(), Err(MeshError::MissingPosition));
        assert_eq!(
            MeshBuilder::new().build_standard(),
            Err(MeshError::MissingPosition)
        );
        assert_eq!(
            MeshBuilder::new().positions(&[]).build(),
            Err(MeshError::EmptyMesh)
        );
        assert_eq!(
            triangle_builder().normals(&[[0.0, 0.0, 1.0]]).build(),
            Err(MeshError::AttributeCountMismatch {
                semantic: VertexSemantic::Normal,
                expected: 3,
                actual: 1
            })
        );
        assert_eq!(
            triangle_builder().uvs(&[[0.0; 2]; 4]).build_standard(),
            Err(MeshError::AttributeCountMismatch {
                semantic: VertexSemantic::TexCoord(0),
                expected: 3,
                actual: 4
            })
        );
        assert_eq!(
            triangle_builder()
                .custom(9, VertexFormat::Float32x2, 6, &[0u8; 20])
                .build(),
            Err(MeshError::InvalidAttributeData {
                semantic: VertexSemantic::Custom(9),
                byte_len: 20,
                element_size: 8
            })
        );
        assert_eq!(
            triangle_builder()
                .custom(9, VertexFormat::Float32, 6, &[0u8; 8])
                .build(),
            Err(MeshError::AttributeCountMismatch {
                semantic: VertexSemantic::Custom(9),
                expected: 3,
                actual: 2
            })
        );
        assert_eq!(
            triangle_builder()
                .custom(9, VertexFormat::Float32, 1, &[0u8; 12])
                .normals(&[[0.0; 3]; 3])
                .build(),
            Err(MeshError::DuplicateShaderLocation { location: 1 })
        );
        assert_eq!(
            triangle_builder().tangents(&[[0.0; 4]; 3]).build_standard(),
            Err(MeshError::NotInStandardLayout {
                semantic: VertexSemantic::Tangent
            })
        );
        assert_eq!(
            triangle_builder()
                .custom(2, VertexFormat::Float32, 9, &[0u8; 12])
                .build_standard(),
            Err(MeshError::NotInStandardLayout {
                semantic: VertexSemantic::Custom(2)
            })
        );
    }

    #[test]
    fn accessor_errors() {
        let mut mesh = triangle_builder().build().unwrap();
        assert!(matches!(
            mesh.read_attribute::<[f32; 3]>(VertexSemantic::Normal),
            Err(MeshError::MissingAttribute {
                semantic: VertexSemantic::Normal
            })
        ));
        assert!(matches!(
            mesh.read_attribute::<[f32; 2]>(VertexSemantic::Position),
            Err(MeshError::AttributeSizeMismatch {
                semantic: VertexSemantic::Position,
                format: VertexFormat::Float32x3,
                type_size: 8
            })
        ));
        assert_eq!(
            mesh.set_position(3, Vec3::ONE),
            Err(MeshError::VertexOutOfRange {
                index: 3,
                vertex_count: 3
            })
        );
        assert_eq!(
            mesh.write_attribute(VertexSemantic::Position, 2, &[[0f32; 3]; 2]),
            Err(MeshError::VertexOutOfRange {
                index: 3,
                vertex_count: 3
            })
        );
        assert_eq!(
            mesh.compute_smooth_normals(),
            Err(MeshError::MissingAttribute {
                semantic: VertexSemantic::Normal
            })
        );
        let mut colored = triangle_builder()
            .custom(3, VertexFormat::Float32x2, 5, &[0u8; 24])
            .build()
            .unwrap();
        // Relabel the Float32x2 custom attribute as Normal: wrong format for normals.
        colored.layout.attributes[1].semantic = VertexSemantic::Normal;
        assert_eq!(
            colored.compute_smooth_normals(),
            Err(MeshError::AttributeFormatMismatch {
                semantic: VertexSemantic::Normal,
                expected: VertexFormat::Float32x3,
                actual: VertexFormat::Float32x2
            })
        );
        let mut lines = MeshData::from_standard_vertices_with_topology(
            vec![StandardVertex::zeroed(); 2],
            None,
            PrimitiveTopology::LineList,
        )
        .unwrap();
        assert_eq!(
            lines.compute_smooth_normals(),
            Err(MeshError::UnsupportedTopology {
                operation: "compute_smooth_normals",
                topology: PrimitiveTopology::LineList
            })
        );
        assert!(lines.flip_winding().is_ok());
        let mut strip = MeshData::from_standard_vertices_with_topology(
            vec![StandardVertex::zeroed(); 4],
            None,
            PrimitiveTopology::TriangleStrip,
        )
        .unwrap();
        assert!(matches!(
            strip.compute_flat_normals(),
            Err(MeshError::UnsupportedTopology { .. })
        ));
        assert!(matches!(
            strip.flip_winding(),
            Err(MeshError::UnsupportedTopology { .. })
        ));
        assert!(matches!(
            strip.transform(&Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0))),
            Err(MeshError::UnsupportedTopology { .. })
        ));
    }

    #[test]
    fn errors_display_and_are_std_errors() {
        let errors = [
            MeshError::MissingPosition,
            MeshError::IndexOutOfRange {
                index: 9,
                vertex_count: 3,
            },
            MeshError::NotInStandardLayout {
                semantic: VertexSemantic::Custom(4),
            },
        ];
        for e in errors {
            let boxed: Box<dyn std::error::Error> = Box::new(e.clone());
            assert!(!boxed.to_string().is_empty());
        }
        assert!(MeshError::NotInStandardLayout {
            semantic: VertexSemantic::Custom(4)
        }
        .to_string()
        .contains("Custom(4)"));
    }

    #[test]
    fn interleaving_is_correct() {
        let positions = quad_positions();
        let uvs = [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];
        let colors = [
            [1.0, 0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 1.0],
            [1.0; 4],
        ];
        let mesh = MeshBuilder::new()
            .positions(&positions)
            .uvs(&uvs)
            .colors(&colors)
            .indices_u16(&[0, 1, 2, 0, 2, 3])
            .build()
            .unwrap();
        assert_eq!(mesh.layout.stride, 12 + 8 + 16);
        assert_eq!(mesh.vertex_count, 4);
        assert_eq!(mesh.triangle_count(), 2);
        assert_eq!(mesh.find_offset(VertexSemantic::TexCoord(0)), 12);
        assert_eq!(mesh.find_offset(VertexSemantic::Color(0)), 20);
        assert_eq!(
            mesh.layout
                .find(VertexSemantic::Color(0))
                .unwrap()
                .shader_location,
            3
        );
        for i in 0..4 {
            let v = &mesh.vertex_data[i * 36..(i + 1) * 36];
            let floats: Vec<f32> = v
                .chunks_exact(4)
                .map(|b| f32::from_ne_bytes(b.try_into().unwrap()))
                .collect();
            assert_eq!(&floats[0..3], &positions[i]);
            assert_eq!(&floats[3..5], &uvs[i]);
            assert_eq!(&floats[5..9], &colors[i]);
        }
        let read: Vec<[f32; 2]> = mesh
            .read_attribute(VertexSemantic::TexCoord(0))
            .unwrap()
            .collect();
        assert_eq!(read, uvs);
        let raw: Vec<&[u8]> = mesh
            .attribute_bytes(VertexSemantic::Color(0))
            .unwrap()
            .collect();
        assert_eq!(raw[1], bytemuck::bytes_of(&colors[1]));
    }

    impl MeshData {
        fn find_offset(&self, s: VertexSemantic) -> u32 {
            self.layout.find(s).unwrap().offset
        }
    }

    #[test]
    fn custom_attribute_round_trip() {
        let bytes: Vec<u8> = (0u8..12).collect();
        let mesh = triangle_builder()
            .normals(&[[0.0, 0.0, 1.0]; 3])
            .custom(42, VertexFormat::Unorm8x4, 9, &bytes)
            .build()
            .unwrap();
        let attr = mesh.layout.find(VertexSemantic::Custom(42)).unwrap();
        assert_eq!(attr.shader_location, 9);
        assert_eq!(attr.format, VertexFormat::Unorm8x4);
        assert_eq!(attr.offset, 24);
        let read: Vec<[u8; 4]> = mesh
            .read_attribute(VertexSemantic::Custom(42))
            .unwrap()
            .collect();
        assert_eq!(read, vec![[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]]);
        let flat: Vec<u8> = mesh
            .attribute_bytes(VertexSemantic::Custom(42))
            .unwrap()
            .flatten()
            .copied()
            .collect();
        assert_eq!(flat, bytes);
    }

    #[test]
    fn bounds_and_sphere() {
        let mesh = MeshBuilder::new()
            .positions(&[[-1.0, 2.0, 0.0], [3.0, -2.0, 1.0], [0.0, 0.0, -4.0]])
            .build()
            .unwrap();
        let b = mesh.bounds();
        assert_eq!(b.min, Vec3::new(-1.0, -2.0, -4.0));
        assert_eq!(b.max, Vec3::new(3.0, 2.0, 1.0));
        let s = mesh.bounding_sphere();
        for p in mesh.positions() {
            assert!(s.radius + 1e-5 >= p.distance(s.center));
        }
        assert_eq!(mesh.positions().count(), 3);
    }

    #[test]
    fn transformed_bounds_are_exact() {
        // A unit sphere rotated 45° about Y: the exact bounds stay (about)
        // the unit cube, while the transformed box grows by √2 in x and z.
        let sphere = crate::primitives::uv_sphere(1.0, 64, 32);
        let rotation = Mat4::from_rotation_y(std::f32::consts::FRAC_PI_4);
        let exact = sphere.bounds_transformed(&rotation).unwrap();
        let conservative = sphere.bounds().transformed(&rotation);
        assert!(
            exact.max.x <= 1.0 + 1e-4 && exact.min.x >= -1.0 - 1e-4,
            "{exact:?}"
        );
        assert!(conservative.max.x > 1.4, "{conservative:?}");
        // Identity: the plain bounds.
        assert_eq!(
            sphere.bounds_transformed(&Mat4::IDENTITY),
            Some(sphere.bounds())
        );
        // Translation moves the box exactly.
        let t = Mat4::from_translation(Vec3::new(0.0, 2.0, 0.0));
        let moved = sphere.bounds_transformed(&t).unwrap();
        assert!((moved.min.y - 1.0).abs() < 1e-5 && (moved.max.y - 3.0).abs() < 1e-5);
        // No vertices (public fields edited by hand): no bounds.
        let mut empty = sphere.clone();
        empty.vertex_data.clear();
        empty.vertex_count = 0;
        empty.indices = None;
        assert_eq!(empty.bounds_transformed(&rotation), None);
    }

    #[test]
    fn known_triangle_normals() {
        // CCW in the XY plane seen from +Z: normal +Z.
        let mut mesh = triangle_builder().normals(&[[0.0; 3]; 3]).build().unwrap();
        mesh.compute_flat_normals().unwrap();
        let normals: Vec<[f32; 3]> = mesh
            .read_attribute(VertexSemantic::Normal)
            .unwrap()
            .collect();
        assert_eq!(normals, vec![[0.0, 0.0, 1.0]; 3]);

        // Reverse winding: -Z.
        let mut mesh = triangle_builder()
            .normals(&[[0.0; 3]; 3])
            .indices_u16(&[0, 2, 1])
            .build()
            .unwrap();
        mesh.compute_smooth_normals().unwrap();
        let normals: Vec<[f32; 3]> = mesh
            .read_attribute(VertexSemantic::Normal)
            .unwrap()
            .collect();
        assert_eq!(normals, vec![[0.0, 0.0, -1.0]; 3]);
    }

    #[test]
    fn smooth_normals_average_shared_vertices() {
        // Two triangles folded at 90° along the X axis share vertices 0 and 1.
        let mut mesh = MeshBuilder::new()
            .positions(&[
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ])
            .normals(&[[0.0; 3]; 4])
            .indices_u16(&[0, 1, 2, 0, 3, 1])
            .build()
            .unwrap();
        mesh.compute_smooth_normals().unwrap();
        let n: Vec<Vec3> = mesh
            .read_attribute::<[f32; 3]>(VertexSemantic::Normal)
            .unwrap()
            .map(Vec3::from_array)
            .collect();
        assert_vec3(n[2], Vec3::Z, EPS);
        assert_vec3(n[3], Vec3::Y, EPS);
        assert_vec3(n[0], Vec3::new(0.0, 1.0, 1.0).normalize(), EPS);
        assert_vec3(n[1], Vec3::new(0.0, 1.0, 1.0).normalize(), EPS);
    }

    #[test]
    fn flat_normals_unweld_indexed_meshes() {
        let mut mesh = MeshBuilder::new()
            .positions(&[
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ])
            .indices_u16(&[0, 1, 2, 0, 3, 1])
            .build_standard()
            .unwrap();
        mesh.compute_flat_normals().unwrap();
        assert!(mesh.indices.is_none());
        assert_eq!(mesh.vertex_count, 6);
        assert!(mesh.validate().is_ok());
        let n: Vec<[f32; 3]> = mesh
            .read_attribute(VertexSemantic::Normal)
            .unwrap()
            .collect();
        assert_eq!(&n[..3], &[[0.0, 0.0, 1.0]; 3]);
        assert_eq!(&n[3..], &[[0.0, 1.0, 0.0]; 3]);
        let p: Vec<Vec3> = mesh.positions().collect();
        assert_eq!(p[3], Vec3::ZERO);
        assert_eq!(p[4], Vec3::Z);
    }

    #[test]
    fn dynamic_position_update() {
        let mut mesh = MeshData::from_standard_vertices(
            vec![
                StandardVertex::new([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0], [1.0; 4]),
                StandardVertex::new([1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0], [1.0; 4]),
                StandardVertex::new([0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0], [1.0; 4]),
            ],
            None,
        )
        .unwrap();
        mesh.set_position(1, Vec3::new(5.0, 0.0, -2.0)).unwrap();
        assert_eq!(mesh.positions().nth(1), Some(Vec3::new(5.0, 0.0, -2.0)));
        assert_eq!(mesh.bounds().max.x, 5.0);
        assert_eq!(mesh.bounds().min.z, -2.0);
        // Other attributes of that vertex are untouched.
        let v: &StandardVertex = bytemuck::from_bytes(&mesh.vertex_data[48..96]);
        assert_eq!(v.uv, [1.0, 0.0]);
        assert_eq!(v.normal, [0.0, 0.0, 1.0]);
        // Bulk write.
        mesh.write_attribute(VertexSemantic::Color(0), 0, &[[0.5f32; 4]; 3])
            .unwrap();
        let colors: Vec<[f32; 4]> = mesh
            .read_attribute(VertexSemantic::Color(0))
            .unwrap()
            .collect();
        assert_eq!(colors, vec![[0.5; 4]; 3]);
        assert!(mesh.validate().is_ok());
    }

    #[test]
    fn tangents_on_quad() {
        let mut mesh = MeshBuilder::new()
            .positions(&quad_positions())
            .normals(&[[0.0, 0.0, 1.0]; 4])
            .uvs(&[[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]])
            .tangents(&[[0.0; 4]; 4])
            .indices_u16(&[0, 1, 2, 0, 2, 3])
            .build()
            .unwrap();
        mesh.compute_tangents().unwrap();
        let tangents: Vec<[f32; 4]> = mesh
            .read_attribute(VertexSemantic::Tangent)
            .unwrap()
            .collect();
        for [x, y, z, w] in tangents {
            let t = Vec3::new(x, y, z);
            // u increases along +X.
            assert_vec3(t, Vec3::X, EPS);
            // v increases downwards (-Y): bitangent = cross(N, T) * w = -Y.
            assert_vec3(Vec3::Z.cross(t) * w, Vec3::NEG_Y, EPS);
        }

        // Missing Tangent attribute.
        let mut standard = MeshBuilder::new()
            .positions(&quad_positions())
            .indices_u16(&[0, 1, 2, 0, 2, 3])
            .build_standard()
            .unwrap();
        assert_eq!(
            standard.compute_tangents(),
            Err(MeshError::MissingAttribute {
                semantic: VertexSemantic::Tangent
            })
        );
    }

    #[test]
    fn tangents_with_degenerate_uvs_are_perpendicular() {
        let mut mesh = MeshBuilder::new()
            .positions(&quad_positions()[..3])
            .normals(&[[0.0, 0.0, 1.0]; 3])
            .uvs(&[[0.0, 0.0]; 3])
            .tangents(&[[0.0; 4]; 3])
            .build()
            .unwrap();
        mesh.compute_tangents().unwrap();
        for [x, y, z, w] in mesh
            .read_attribute::<[f32; 4]>(VertexSemantic::Tangent)
            .unwrap()
        {
            let t = Vec3::new(x, y, z);
            assert_f32(t.length(), 1.0, EPS);
            assert_f32(t.dot(Vec3::Z), 0.0, EPS);
            assert_eq!(w, 1.0);
        }
    }

    #[test]
    fn strip_triangles_keep_facing() {
        let mesh = MeshData::from_standard_vertices_with_topology(
            [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0], [2.0, 0.0]]
                .iter()
                .map(|&[x, y]| {
                    StandardVertex::new([x, y, 0.0], [0.0, 0.0, 1.0], [0.0; 2], [1.0; 4])
                })
                .collect(),
            None,
            PrimitiveTopology::TriangleStrip,
        )
        .unwrap();
        let tris: Vec<[u32; 3]> = mesh.triangles().collect();
        assert_eq!(tris, vec![[0, 1, 2], [2, 1, 3], [2, 3, 4]]);
        let p: Vec<Vec3> = mesh.positions().collect();
        let facing: Vec<f32> = tris
            .iter()
            .map(|t| {
                (p[t[1] as usize] - p[t[0] as usize])
                    .cross(p[t[2] as usize] - p[t[0] as usize])
                    .z
            })
            .collect();
        assert!(facing.iter().all(|&z| z < 0.0) || facing.iter().all(|&z| z > 0.0));
        assert_eq!(mesh.triangle_count(), 3);
    }

    #[test]
    fn indices_helpers() {
        let small = Indices::from_u32_compact(vec![0, 1, 65_535]);
        assert_eq!(small.format(), IndexFormat::Uint16);
        assert_eq!(small.as_bytes().len(), 6);
        let big = Indices::from_u32_compact(vec![0, 65_536]);
        assert_eq!(big.format(), IndexFormat::Uint32);
        assert_eq!(big.as_bytes().len(), 8);
        assert_eq!(big.iter().collect::<Vec<_>>(), vec![0, 65_536]);
        assert_eq!(small.get(2), Some(65_535));
        assert_eq!(small.get(3), None);
        assert_eq!(small.len(), 3);
        assert!(!small.is_empty());
        assert_eq!(
            Indices::from(vec![1u16, 2]).as_bytes(),
            bytemuck::cast_slice::<u16, u8>(&[1, 2])
        );
        assert_eq!(Indices::from(vec![7u32]).iter().next(), Some(7));
    }

    #[test]
    fn flip_winding_indexed_and_not() {
        let mut indexed = triangle_builder()
            .indices_u16(&[0, 1, 2])
            .build_standard()
            .unwrap();
        indexed.flip_winding().unwrap();
        assert_eq!(
            indexed.indices.as_ref().unwrap().iter().collect::<Vec<_>>(),
            vec![0, 2, 1]
        );

        let mut plain = triangle_builder().build_standard().unwrap();
        plain.flip_winding().unwrap();
        let p: Vec<Vec3> = plain.positions().collect();
        assert_eq!(p, vec![Vec3::ZERO, Vec3::Y, Vec3::X]);
    }

    #[test]
    fn transform_mirrors_correctly() {
        let mut mesh = MeshBuilder::new()
            .positions(&quad_positions())
            .normals(&[[0.0, 0.0, 1.0]; 4])
            .uvs(&[[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]])
            .tangents(&[[0.0; 4]; 4])
            .indices_u16(&[0, 1, 2, 0, 2, 3])
            .build()
            .unwrap();
        mesh.compute_tangents().unwrap();
        // Mirror across the XY plane: the quad now faces -Z.
        let mirror = Mat4::from_scale(Vec3::new(1.0, 1.0, -1.0))
            * Mat4::from_translation(Vec3::new(0.0, 0.0, 2.0));
        mesh.transform(&mirror).unwrap();
        let p: Vec<Vec3> = mesh.positions().collect();
        assert_vec3(p[0], Vec3::new(-1.0, -1.0, -2.0), EPS);
        let normals: Vec<Vec3> = mesh
            .read_attribute::<[f32; 3]>(VertexSemantic::Normal)
            .unwrap()
            .map(Vec3::from_array)
            .collect();
        for (tri, n) in mesh.triangles().zip(normals.iter()) {
            let [a, b, c] = tri.map(|i| p[i as usize]);
            let face = (b - a).cross(c - a).normalize();
            assert_vec3(face, Vec3::NEG_Z, EPS);
            assert_vec3(*n, Vec3::NEG_Z, EPS);
        }
        // Tangent frame still satisfies the documented convention.
        for [x, y, z, w] in mesh
            .read_attribute::<[f32; 4]>(VertexSemantic::Tangent)
            .unwrap()
        {
            let t = Vec3::new(x, y, z);
            assert_vec3(t, Vec3::X, EPS);
            assert_vec3(Vec3::NEG_Z.cross(t) * w, Vec3::NEG_Y, EPS);
        }

        // A plain rotation keeps winding.
        let mut rotated = triangle_builder()
            .indices_u16(&[0, 1, 2])
            .build_standard()
            .unwrap();
        rotated
            .transform(&Mat4::from_rotation_y(std::f32::consts::FRAC_PI_2))
            .unwrap();
        assert_eq!(
            rotated.indices.as_ref().unwrap().iter().collect::<Vec<_>>(),
            vec![0, 1, 2]
        );
        let n: Vec<[f32; 3]> = rotated
            .read_attribute(VertexSemantic::Normal)
            .unwrap()
            .collect();
        assert_vec3(Vec3::from_array(n[0]), Vec3::X, EPS);
    }

    #[test]
    fn build_standard_fills_defaults() {
        let mesh = triangle_builder()
            .indices_u32(&[0, 1, 2])
            .build_standard()
            .unwrap();
        assert!(mesh.layout.is_standard());
        let v: &[StandardVertex] = bytemuck::cast_slice(&mesh.vertex_data);
        for vertex in v {
            assert_eq!(vertex.normal, [0.0, 0.0, 1.0], "computed smooth normal");
            assert_eq!(vertex.uv, [0.0, 0.0]);
            assert_eq!(vertex.color, [1.0; 4]);
        }
        let points = triangle_builder()
            .topology(PrimitiveTopology::PointList)
            .build_standard()
            .unwrap();
        let v: &[StandardVertex] = bytemuck::cast_slice(&points.vertex_data);
        assert!(v.iter().all(|v| v.normal == [0.0, 1.0, 0.0]));
        assert_eq!(points.topology, PrimitiveTopology::PointList);
        let given = triangle_builder()
            .normals(&[[1.0, 0.0, 0.0]; 3])
            .build_standard()
            .unwrap();
        let v: &[StandardVertex] = bytemuck::cast_slice(&given.vertex_data);
        assert!(v.iter().all(|v| v.normal == [1.0, 0.0, 0.0]));
    }

    #[test]
    fn positions_empty_without_position_attribute() {
        let mut mesh = triangle_builder().build().unwrap();
        mesh.layout.attributes.clear();
        assert_eq!(mesh.positions().count(), 0);
        assert!(mesh.bounds().is_empty());
    }
}
