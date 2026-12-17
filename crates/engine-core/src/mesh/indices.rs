//! Index buffers and primitive topology: [`IndexFormat`], [`Indices`] and
//! [`PrimitiveTopology`].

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
    ///
    /// In a strip topology, index 65 535 is a primitive restart on the GPU,
    /// so [`MeshData::validate`](super::MeshData::validate) rejects it there
    /// ([`MeshError::StripRestartIndex`](super::MeshError::StripRestartIndex));
    /// [`Indices::compact`] picks 32-bit indices in that case.
    U16(Vec<u16>),
    /// 32-bit indices.
    U32(Vec<u32>),
}

impl Indices {
    /// Converts 32-bit indices to 16-bit when every index fits in a `u16`,
    /// halving the index buffer size.
    ///
    /// For strips use [`Indices::compact`]: in a 16-bit strip, index 65 535
    /// is a primitive restart.
    pub fn from_u32_compact(indices: Vec<u32>) -> Self {
        if indices.iter().all(|&i| i <= u32::from(u16::MAX)) {
            // Every value fits, so the conversion is lossless.
            Indices::U16(indices.into_iter().map(|i| i as u16).collect())
        } else {
            Indices::U32(indices)
        }
    }

    /// As [`Indices::from_u32_compact`], for indices drawn with `topology`:
    /// strips keep 32-bit indices when any index is 65 535, which a 16-bit
    /// strip would read as a primitive restart.
    pub fn compact(indices: Vec<u32>, topology: PrimitiveTopology) -> Self {
        let strip = matches!(
            topology,
            PrimitiveTopology::TriangleStrip | PrimitiveTopology::LineStrip
        );
        if strip && indices.contains(&u32::from(u16::MAX)) {
            Indices::U32(indices)
        } else {
            Self::from_u32_compact(indices)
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

    pub(super) fn swap(&mut self, a: usize, b: usize) {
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

#[cfg(test)]
mod tests {
    use super::*;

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
    fn a_strip_with_index_65535_stays_32_bit() {
        // In a 16-bit strip, 0xFFFF is a primitive restart, not a vertex.
        for topology in [
            PrimitiveTopology::TriangleStrip,
            PrimitiveTopology::LineStrip,
        ] {
            let indices = Indices::compact(vec![0, 1, 65_535, 2], topology);
            assert_eq!(indices, Indices::U32(vec![0, 1, 65_535, 2]), "{topology:?}");
        }
        // Strips without that index still narrow.
        let small = Indices::compact(vec![0, 1, 65_534], PrimitiveTopology::TriangleStrip);
        assert_eq!(small, Indices::U16(vec![0, 1, 65_534]));
    }

    #[test]
    fn lists_still_compact() {
        for topology in [
            PrimitiveTopology::PointList,
            PrimitiveTopology::LineList,
            PrimitiveTopology::TriangleList,
        ] {
            let indices = Indices::compact(vec![0, 1, 65_535], topology);
            assert_eq!(indices, Indices::U16(vec![0, 1, 65_535]), "{topology:?}");
            let big = Indices::compact(vec![0, 65_536], topology);
            assert_eq!(big.format(), IndexFormat::Uint32, "{topology:?}");
        }
    }
}
