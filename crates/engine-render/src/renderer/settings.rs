//! [`RenderSettings`]: the renderer configuration.

use super::ToneMapping;
#[cfg(doc)]
use super::{EffectiveFeatures, FeatureStatus, RenderStats, Renderer};

/// Renderer configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RenderSettings {
    /// Requested MSAA sample count (1 = off). Rounded down to a power of
    /// two and lowered further if the device rejects it; the count in use
    /// is reported by [`Renderer::sample_count`] (before the first frame,
    /// once [`Renderer::resolve_sample_count`] ran),
    /// [`Engine::sample_count`](crate::Engine::sample_count) and
    /// [`RenderStats::sample_count`]; [`Renderer::effective_features`]
    /// has both counts of the last frame
    /// ([`EffectiveFeatures::sample_count_lowered`]).
    pub sample_count: u32,
    /// Depth buffer format (`None` = no depth buffer).
    pub depth_format: Option<wgpu::TextureFormat>,
    /// Skips nodes whose bounds are entirely outside the camera's view
    /// volume, counted in [`RenderStats::nodes_culled`]: each node's mesh
    /// bounds, transformed by the node's transform, against the frustum of
    /// the frame's camera and aspect ratio. Only nodes drawn with a built-in
    /// shader are culled; nodes with a custom shader, with [`Node::cull`]
    /// off, instanced nodes and nodes with a dynamic mesh are always drawn.
    /// On by default.
    ///
    /// [`Node::cull`]: crate::Node::cull
    pub frustum_culling: bool,
    /// High dynamic range rendering and its tone-mapping curve (see
    /// [`ToneMapping`]); [`ToneMapping::None`], the default, renders
    /// straight into the output. Hooks that request an intermediate format
    /// ([`FrameHooks::intermediate_format`](crate::FrameHooks::intermediate_format))
    /// own the output, so the renderer does not tone map for them: their
    /// passes can use [`TONE_MAPPING_WGSL`](crate::TONE_MAPPING_WGSL).
    pub tone_mapping: ToneMapping,
    /// Size in texels of the directional light's square shadow map; 0, the
    /// default, turns shadows off. Values are clamped to 16..=8192 (and the
    /// device's texture size limit). The scene's
    /// [`ShadowSettings`](crate::ShadowSettings) control the distance and
    /// biases. Typical sizes are 1024 to 4096.
    pub shadow_map_size: u32,
    /// Size in texels of each layer of the local lights' shadow map; 0, the
    /// default, turns their shadows off. Only lights with
    /// [`LocalLight::shadows`](engine_core::LocalLight::shadows) cast, at
    /// most [`MAX_LOCAL_SHADOW_LAYERS`](crate::MAX_LOCAL_SHADOW_LAYERS)
    /// layers per frame. Clamped like `shadow_map_size`; 512 to 1024 is
    /// typical.
    pub local_shadow_map_size: u32,
    /// Draws the depth of opaque nodes in a pass of its own before the main
    /// pass, so the main pass shades each pixel's front surface only
    /// (counted in [`RenderStats::prepass_draw_calls`]). Off by default:
    /// it pays when shading is expensive (many lights, shadows, PBR) and
    /// opaque surfaces overlap. Nodes drawn with a built-in shader, opaque,
    /// depth tested and written with `<=` and without an alpha cutoff take
    /// part; the others are drawn by the main pass alone, as before. Needs
    /// a depth buffer.
    /// Ambient occlusion, occlusion culling and tiled lighting turn it on
    /// as well ([`FeatureStatus::Implied`] in
    /// [`Renderer::effective_features`]).
    ///
    /// Depth masks (opaque materials that write depth but no colour, see
    /// [`RenderState::color_write`](crate::RenderState::color_write)) are
    /// drawn before every other opaque draw, with or without the prepass,
    /// so they hide the same surfaces either way. Apart from that the order
    /// of opaque draws is not defined: an opaque material whose depth
    /// compare is not `Less` or `LessEqual` depends on it, and with the
    /// prepass it is tested against the complete opaque depth.
    pub depth_prepass: bool,
    /// Tests every instance of the depth prepass's nodes against the view
    /// and a hierarchical depth buffer on the GPU, and draws only the
    /// visible ones (indirect draws of a compacted instance buffer). Off by
    /// default. Turns the depth prepass on; nodes need a built-in shader,
    /// a [`MeshUsage::Static`](crate::MeshUsage::Static) mesh and
    /// [`Node::cull`](crate::Node::cull), instanced nodes included (each
    /// instance is tested). The objects visible in the previous frame are
    /// drawn first and the rest tested against their depth, so a node
    /// that becomes visible is drawn in the same frame and no pixel
    /// changes. Pays when much of a scene's geometry is hidden behind other
    /// opaque geometry. Needs a depth buffer and compute shaders; ignored
    /// otherwise
    /// ([`Renderer::effective_features`] reports whether it was in effect,
    /// and why not).
    pub occlusion_culling: bool,
    /// Tiled lighting: the built-in lit shaders shade with up to
    /// [`MAX_TILED_LIGHTS`](crate::MAX_TILED_LIGHTS) local lights instead of
    /// [`MAX_LOCAL_LIGHTS`](crate::MAX_LOCAL_LIGHTS). After the depth
    /// prepass (which this turns on), a compute pass finds the lights that
    /// can reach each 16 × 16 pixel tile, and each fragment loops over its
    /// tile's lights only. Shadows stay with the `MAX_LOCAL_LIGHTS` nearest
    /// lights, and custom shaders see those in `FrameGlobals::local_lights`
    /// unless they read the tiles themselves (see the custom-rendering
    /// guide). Needs a depth buffer and compute shaders; ignored otherwise
    /// ([`Renderer::effective_features`] reports whether it was in effect,
    /// and why not).
    pub tiled_lighting: bool,
    /// **Experimental, Apple GPUs.** Order-independent transparency:
    /// blended surfaces of the built-in shaders with
    /// [`BlendMode::AlphaBlend`](crate::BlendMode::AlphaBlend) or
    /// [`BlendMode::Premultiplied`](crate::BlendMode::Premultiplied) are
    /// combined by weighted blended order-independent transparency instead
    /// of being sorted back to front, so intersecting and overlapping
    /// surfaces need no order. Their colour and alpha are summed, weighted
    /// by depth, into two extra targets of the main pass that stay in tile
    /// memory (memoryless), and a draw in the same pass reads them back
    /// (framebuffer fetch) and blends their average over the scene. The
    /// result approximates sorted blending: exact for one layer, a
    /// depth-weighted average where layers overlap. Other blended draws
    /// stay sorted and come after. Needs the `experimental-metal` feature,
    /// [`GpuConfig::passthrough_shaders`](crate::GpuConfig::passthrough_shaders)
    /// and an Apple GPU (not the iOS simulator); ignored otherwise
    /// ([`Renderer::effective_features`] tells which:
    /// [`FeatureStatus::UnsupportedBuild`] or
    /// [`FeatureStatus::UnsupportedDevice`]).
    pub order_independent_transparency: bool,
}

impl Default for RenderSettings {
    /// 4× MSAA with a `Depth32Float` depth buffer, frustum culling on, no
    /// tone mapping, no shadows, no depth prepass, no occlusion culling, no
    /// tiled lighting, sorted transparency.
    fn default() -> Self {
        Self {
            sample_count: 4,
            depth_format: Some(wgpu::TextureFormat::Depth32Float),
            frustum_culling: true,
            tone_mapping: ToneMapping::None,
            shadow_map_size: 0,
            local_shadow_map_size: 0,
            depth_prepass: false,
            occlusion_culling: false,
            tiled_lighting: false,
            order_independent_transparency: false,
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
        assert!(s.frustum_culling);
        assert_eq!(s.tone_mapping, ToneMapping::None);
        assert_eq!(s.shadow_map_size, 0);
        assert_eq!(s.local_shadow_map_size, 0);
        assert!(!s.depth_prepass);
        assert!(!s.occlusion_culling);
        assert!(!s.tiled_lighting);
        assert!(!s.order_independent_transparency);
    }
}
