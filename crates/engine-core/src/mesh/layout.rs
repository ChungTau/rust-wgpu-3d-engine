//! Vertex semantics, attributes and layouts: [`VertexSemantic`] with its
//! standard shader locations, [`VertexAttribute`], [`VertexLayout`] and
//! [`VertexLayoutBuilder`].

use std::fmt;

#[cfg(doc)]
use super::{MeshData, StandardVertex};
use super::{MeshError, VertexFormat};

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

    /// The standard layout (see the [module docs](super)), matching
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

#[cfg(test)]
mod tests {
    use super::*;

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
}
