//! [`RenderSettings`]: the renderer configuration.

#[cfg(doc)]
use super::{RenderStats, Renderer};

/// Renderer configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RenderSettings {
    /// Requested MSAA sample count (1 = off). Rounded down to a power of
    /// two and lowered further if the device rejects it; the count in use
    /// is reported by [`Renderer::sample_count`] (before the first frame,
    /// once [`Renderer::resolve_sample_count`] ran),
    /// [`Engine::sample_count`](crate::Engine::sample_count) and
    /// [`RenderStats::sample_count`].
    pub sample_count: u32,
    /// Depth buffer format (`None` = no depth buffer).
    pub depth_format: Option<wgpu::TextureFormat>,
}

impl Default for RenderSettings {
    /// 4× MSAA with a `Depth32Float` depth buffer.
    fn default() -> Self {
        Self {
            sample_count: 4,
            depth_format: Some(wgpu::TextureFormat::Depth32Float),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_settings() {
        let s = RenderSettings::default();
        assert_eq!(s.sample_count, 4);
        assert_eq!(s.depth_format, Some(wgpu::TextureFormat::Depth32Float));
    }
}
