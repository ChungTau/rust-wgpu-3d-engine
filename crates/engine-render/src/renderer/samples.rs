//! MSAA sample-count resolution: what a resolved count depends on, and
//! resolving it ahead of the first frame.

use super::Renderer;
#[cfg(doc)]
use crate::hooks::FrameHooks;
use crate::target::probe_sample_count;

/// What a resolved sample count depends on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct SampleKey {
    pub(super) color: wgpu::TextureFormat,
    pub(super) depth: Option<wgpu::TextureFormat>,
    pub(super) requested: u32,
}

impl Renderer {
    /// The MSAA sample count in use for the current settings: the count of
    /// the attachments of the last encoded frame, or, before a frame was
    /// encoded with these settings, the count found by
    /// [`Renderer::resolve_sample_count`]. `None` if neither is known yet
    /// (no frame encoded and nothing resolved since the settings or the
    /// device last changed).
    ///
    /// [`Engine`](crate::Engine) resolves the count when it is created, so
    /// [`Engine::sample_count`](crate::Engine::sample_count) is always
    /// known.
    pub fn sample_count(&self) -> Option<u32> {
        self.resolved_samples
            .filter(|(key, _)| {
                key.requested == self.settings.sample_count
                    && key.depth == self.settings.depth_format
            })
            .map(|(_, samples)| samples)
    }

    /// Resolves, without rendering, the MSAA sample count this renderer
    /// will use for a target of `format` with the current settings: the
    /// requested count rounded down to a power of two and stepped down
    /// (8 → 4 → 2 → 1) while `device` rejects a multisampled colour or depth
    /// attachment (probed with 1×1 textures). The result is cached and
    /// reported by [`Renderer::sample_count`] until a frame is encoded; the
    /// frame itself applies the same rule to its attachments, so the two
    /// agree.
    ///
    /// Call it as soon as the device and the target format are known (for
    /// example when a surface is configured). If [`FrameHooks`] render the
    /// main pass into an intermediate texture, pass that format.
    pub fn resolve_sample_count(
        &mut self,
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
    ) -> u32 {
        let key = SampleKey {
            color: format,
            depth: self.settings.depth_format,
            requested: self.settings.sample_count,
        };
        if self.device.as_ref() != Some(device) {
            self.invalidate_device();
            self.device = Some(device.clone());
        }
        if let Some((cached, samples)) = self.resolved_samples {
            if cached == key {
                return samples;
            }
        }
        let samples = probe_sample_count(device, format, key.depth, key.requested);
        self.resolved_samples = Some((key, samples));
        samples
    }
}
