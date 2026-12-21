//! Resolution controls for the existing screen-space passes.

use super::MAX_BLOOM_LEVELS;

/// Working resolution of the ambient-occlusion estimator.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SsaoResolution {
    /// Estimate and filter occlusion at the viewport's resolution.
    #[default]
    Full,
    /// Estimate on clipped 2×2 footprints and upsample using full-resolution depth.
    Half,
}

impl SsaoResolution {
    pub(super) fn estimator_size(self, size: (u32, u32)) -> (u32, u32) {
        match self {
            Self::Full => size,
            Self::Half => (size.0.div_ceil(2), size.1.div_ceil(2)),
        }
    }
}

/// Optional controls for the passes enabled by the scene's AO and bloom settings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PostProcessQuality {
    /// Ambient-occlusion working resolution.
    pub ambient_occlusion: SsaoResolution,
    /// Maximum bloom mip count, clamped to the range 1 through MAX_BLOOM_LEVELS.
    /// The scene's bloom setting controls whether bloom runs.
    pub bloom_max_levels: u32,
}

impl Default for PostProcessQuality {
    fn default() -> Self {
        Self {
            ambient_occlusion: SsaoResolution::Full,
            bloom_max_levels: MAX_BLOOM_LEVELS,
        }
    }
}

/// Ambient-occlusion intermediates used in a recorded frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SsaoWork {
    /// Selected estimator resolution.
    pub resolution: SsaoResolution,
    /// Full-resolution prepass depth input extent.
    pub depth_extent: [u32; 2],
    /// RG visibility/depth estimator target extent.
    pub raw_extent: [u32; 2],
    /// RG visibility/depth output bound by the main pass.
    pub output_extent: [u32; 2],
    /// Logical bytes of the estimator target, excluding driver padding.
    pub raw_bytes: u64,
    /// Logical bytes of the output target, excluding driver padding.
    pub output_bytes: u64,
}

/// Bloom intermediates used in a recorded frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BloomWork {
    /// Extent of the first mip.
    pub base_extent: [u32; 2],
    /// Number of mips recorded and blended.
    pub levels: u32,
    /// Logical bytes of all bloom mips, excluding driver padding.
    pub texture_bytes: u64,
}

/// Intermediate texture work of the last successfully recorded frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PostProcessReport {
    /// Ambient-occlusion work if those commands were recorded.
    pub ambient_occlusion: Option<SsaoWork>,
    /// Bloom work if those commands were recorded.
    pub bloom: Option<BloomWork>,
}

impl super::Renderer {
    /// Chooses the resolution and mip cap for the scene's AO and bloom passes.
    pub fn set_post_process_quality(&mut self, quality: PostProcessQuality) {
        let quality = PostProcessQuality {
            bloom_max_levels: quality.bloom_max_levels.clamp(1, MAX_BLOOM_LEVELS),
            ..quality
        };
        if self.post_process_quality != quality {
            self.post_process_quality = quality;
            self.post_process_report = PostProcessReport::default();
        }
    }

    /// Current resolution and mip-cap settings.
    pub fn post_process_quality(&self) -> PostProcessQuality {
        self.post_process_quality
    }

    /// Actual AO and bloom texture work of the last successfully recorded frame.
    pub fn post_process_report(&self) -> PostProcessReport {
        self.post_process_report
    }
}
