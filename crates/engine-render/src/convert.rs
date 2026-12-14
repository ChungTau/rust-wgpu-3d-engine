//! Conversions from engine-core geometry descriptions to wgpu types.

use engine_core::{IndexFormat, PrimitiveTopology, VertexFormat, VertexLayout};

use crate::shader::InputKind;

/// The wgpu vertex format with the same name.
pub fn vertex_format(format: VertexFormat) -> wgpu::VertexFormat {
    match format {
        VertexFormat::Uint8x4 => wgpu::VertexFormat::Uint8x4,
        VertexFormat::Unorm8x4 => wgpu::VertexFormat::Unorm8x4,
        VertexFormat::Snorm8x4 => wgpu::VertexFormat::Snorm8x4,
        VertexFormat::Uint16x2 => wgpu::VertexFormat::Uint16x2,
        VertexFormat::Uint16x4 => wgpu::VertexFormat::Uint16x4,
        VertexFormat::Sint16x2 => wgpu::VertexFormat::Sint16x2,
        VertexFormat::Sint16x4 => wgpu::VertexFormat::Sint16x4,
        VertexFormat::Unorm16x2 => wgpu::VertexFormat::Unorm16x2,
        VertexFormat::Unorm16x4 => wgpu::VertexFormat::Unorm16x4,
        VertexFormat::Float16x2 => wgpu::VertexFormat::Float16x2,
        VertexFormat::Float16x4 => wgpu::VertexFormat::Float16x4,
        VertexFormat::Float32 => wgpu::VertexFormat::Float32,
        VertexFormat::Float32x2 => wgpu::VertexFormat::Float32x2,
        VertexFormat::Float32x3 => wgpu::VertexFormat::Float32x3,
        VertexFormat::Float32x4 => wgpu::VertexFormat::Float32x4,
        VertexFormat::Uint32 => wgpu::VertexFormat::Uint32,
        VertexFormat::Uint32x2 => wgpu::VertexFormat::Uint32x2,
        VertexFormat::Uint32x3 => wgpu::VertexFormat::Uint32x3,
        VertexFormat::Uint32x4 => wgpu::VertexFormat::Uint32x4,
        VertexFormat::Sint32 => wgpu::VertexFormat::Sint32,
        VertexFormat::Sint32x2 => wgpu::VertexFormat::Sint32x2,
        VertexFormat::Sint32x3 => wgpu::VertexFormat::Sint32x3,
        VertexFormat::Sint32x4 => wgpu::VertexFormat::Sint32x4,
    }
}

/// The scalar type a shader reads for a vertex format (normalised integer
/// formats read as floats).
pub fn vertex_format_kind(format: VertexFormat) -> InputKind {
    use VertexFormat::*;
    match format {
        Unorm8x4 | Snorm8x4 | Unorm16x2 | Unorm16x4 | Float16x2 | Float16x4 | Float32
        | Float32x2 | Float32x3 | Float32x4 => InputKind::Float,
        Uint8x4 | Uint16x2 | Uint16x4 | Uint32 | Uint32x2 | Uint32x3 | Uint32x4 => InputKind::Uint,
        Sint16x2 | Sint16x4 | Sint32 | Sint32x2 | Sint32x3 | Sint32x4 => InputKind::Sint,
    }
}

/// The wgpu index format with the same name.
pub fn index_format(format: IndexFormat) -> wgpu::IndexFormat {
    match format {
        IndexFormat::Uint16 => wgpu::IndexFormat::Uint16,
        IndexFormat::Uint32 => wgpu::IndexFormat::Uint32,
    }
}

/// The wgpu topology with the same name.
pub fn topology(topology: PrimitiveTopology) -> wgpu::PrimitiveTopology {
    match topology {
        PrimitiveTopology::PointList => wgpu::PrimitiveTopology::PointList,
        PrimitiveTopology::LineList => wgpu::PrimitiveTopology::LineList,
        PrimitiveTopology::LineStrip => wgpu::PrimitiveTopology::LineStrip,
        PrimitiveTopology::TriangleList => wgpu::PrimitiveTopology::TriangleList,
        PrimitiveTopology::TriangleStrip => wgpu::PrimitiveTopology::TriangleStrip,
    }
}

/// Converts every attribute of `layout` (same offsets and locations).
pub fn vertex_attributes(layout: &VertexLayout) -> Vec<wgpu::VertexAttribute> {
    layout
        .attributes
        .iter()
        .map(|a| wgpu::VertexAttribute {
            format: vertex_format(a.format),
            offset: u64::from(a.offset),
            shader_location: a.shader_location,
        })
        .collect()
}

/// A float vertex format with `components` components (1–4).
pub(crate) fn float_format(components: u32) -> wgpu::VertexFormat {
    match components {
        1 => wgpu::VertexFormat::Float32,
        2 => wgpu::VertexFormat::Float32x2,
        3 => wgpu::VertexFormat::Float32x3,
        _ => wgpu::VertexFormat::Float32x4,
    }
}

/// A 32-bit integer vertex format of the given kind and size.
pub(crate) fn input_format(kind: InputKind, components: u32) -> wgpu::VertexFormat {
    match (kind, components) {
        (InputKind::Float, n) => float_format(n),
        (InputKind::Uint, 1) => wgpu::VertexFormat::Uint32,
        (InputKind::Uint, 2) => wgpu::VertexFormat::Uint32x2,
        (InputKind::Uint, 3) => wgpu::VertexFormat::Uint32x3,
        (InputKind::Uint, _) => wgpu::VertexFormat::Uint32x4,
        (InputKind::Sint, 1) => wgpu::VertexFormat::Sint32,
        (InputKind::Sint, 2) => wgpu::VertexFormat::Sint32x2,
        (InputKind::Sint, 3) => wgpu::VertexFormat::Sint32x3,
        (InputKind::Sint, _) => wgpu::VertexFormat::Sint32x4,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_core::{VertexLayout, VertexSemantic};

    #[test]
    fn standard_layout_converts() {
        let attrs = vertex_attributes(&VertexLayout::standard());
        assert_eq!(attrs.len(), 4);
        assert_eq!(attrs[0].format, wgpu::VertexFormat::Float32x3);
        assert_eq!(attrs[0].offset, 0);
        assert_eq!(attrs[1].shader_location, 1);
        assert_eq!(attrs[2].format, wgpu::VertexFormat::Float32x2);
        assert_eq!(attrs[2].offset, 24);
        assert_eq!(attrs[3].format, wgpu::VertexFormat::Float32x4);
        assert_eq!(attrs[3].shader_location, 3);
    }

    #[test]
    fn custom_layout_converts() {
        let layout = VertexLayout::builder()
            .attribute(VertexSemantic::Position, VertexFormat::Float32x3)
            .attribute_at(VertexSemantic::Custom(1), VertexFormat::Uint8x4, 7)
            .attribute_at(VertexSemantic::Custom(2), VertexFormat::Snorm8x4, 8)
            .build()
            .unwrap();
        let attrs = vertex_attributes(&layout);
        assert_eq!(attrs[1].format, wgpu::VertexFormat::Uint8x4);
        assert_eq!(attrs[1].offset, 12);
        assert_eq!(attrs[1].shader_location, 7);
        assert_eq!(attrs[2].offset, 16);
        assert_eq!(layout.stride, 20);
    }

    #[test]
    fn every_format_has_matching_size_and_kind() {
        use VertexFormat::*;
        let all = [
            Uint8x4, Unorm8x4, Snorm8x4, Uint16x2, Uint16x4, Sint16x2, Sint16x4, Unorm16x2,
            Unorm16x4, Float16x2, Float16x4, Float32, Float32x2, Float32x3, Float32x4, Uint32,
            Uint32x2, Uint32x3, Uint32x4, Sint32, Sint32x2, Sint32x3, Sint32x4,
        ];
        for f in all {
            assert_eq!(u64::from(f.size()), vertex_format(f).size(), "{f:?}");
            let name = format!("{f:?}");
            let expected = if name.starts_with("Uint") {
                InputKind::Uint
            } else if name.starts_with("Sint") {
                InputKind::Sint
            } else {
                InputKind::Float
            };
            assert_eq!(vertex_format_kind(f), expected, "{f:?}");
        }
    }

    #[test]
    fn enum_conversions() {
        assert_eq!(index_format(IndexFormat::Uint16), wgpu::IndexFormat::Uint16);
        assert_eq!(
            topology(PrimitiveTopology::TriangleStrip),
            wgpu::PrimitiveTopology::TriangleStrip
        );
        assert_eq!(
            input_format(InputKind::Sint, 2),
            wgpu::VertexFormat::Sint32x2
        );
        assert_eq!(
            input_format(InputKind::Float, 3),
            wgpu::VertexFormat::Float32x3
        );
    }
}
