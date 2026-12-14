//! [`StandardVertex`]: one vertex of the standard layout.

use bytemuck::{Pod, Zeroable};

#[cfg(doc)]
use super::VertexLayout;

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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::{VertexFormat, VertexLayout, VertexSemantic};
    use std::mem::{offset_of, size_of};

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
}
