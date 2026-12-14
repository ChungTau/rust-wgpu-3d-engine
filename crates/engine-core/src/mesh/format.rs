//! [`VertexFormat`]: the data format of one vertex attribute.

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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::VERTEX_ALIGNMENT;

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
}
