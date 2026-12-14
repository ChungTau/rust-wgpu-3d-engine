//! Presentation surfaces and the policy for surface acquisition problems.

use crate::context::GpuContext;
use crate::error::{GpuError, RenderError};

/// How a presentation surface is configured.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SurfaceConfig {
    /// Presentation mode; falls back to `Fifo` if unsupported.
    pub present_mode: wgpu::PresentMode,
    /// Prefer an sRGB format (the built-in shaders handle either).
    pub prefer_srgb: bool,
    /// Alpha compositing mode (`None` = the first supported mode).
    pub alpha_mode: Option<wgpu::CompositeAlphaMode>,
    /// Maximum number of frames queued for presentation.
    pub desired_maximum_frame_latency: u32,
}

impl Default for SurfaceConfig {
    /// V-synced, sRGB, frame latency 2.
    fn default() -> Self {
        Self {
            present_mode: wgpu::PresentMode::AutoVsync,
            prefer_srgb: true,
            alpha_mode: None,
            desired_maximum_frame_latency: 2,
        }
    }
}

/// The status of a surface texture request, without the texture.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AcquireStatus {
    /// A texture was acquired.
    Success,
    /// A texture was acquired but the surface should be reconfigured.
    Suboptimal,
    /// No texture became available in time.
    Timeout,
    /// The surface is not visible.
    Occluded,
    /// The surface changed and must be reconfigured.
    Outdated,
    /// The surface was lost and must be reconfigured or recreated.
    Lost,
    /// A validation error occurred while acquiring.
    Validation,
}

impl AcquireStatus {
    /// The status of an acquisition result.
    pub fn of(result: &wgpu::CurrentSurfaceTexture) -> Self {
        // Exhaustive on purpose: a new variant must be classified here.
        match result {
            wgpu::CurrentSurfaceTexture::Success(_) => Self::Success,
            wgpu::CurrentSurfaceTexture::Suboptimal(_) => Self::Suboptimal,
            wgpu::CurrentSurfaceTexture::Timeout => Self::Timeout,
            wgpu::CurrentSurfaceTexture::Occluded => Self::Occluded,
            wgpu::CurrentSurfaceTexture::Outdated => Self::Outdated,
            wgpu::CurrentSurfaceTexture::Lost => Self::Lost,
            wgpu::CurrentSurfaceTexture::Validation => Self::Validation,
        }
    }
}

/// What to do about an [`AcquireStatus`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AcquireAction {
    /// Render and present.
    Render,
    /// Render and present, then reconfigure the surface.
    RenderThenReconfigure,
    /// Skip this frame and retry on the next one (the frame request is
    /// kept).
    Skip,
    /// Reconfigure the surface and try again within the same frame.
    ReconfigureAndRetry,
    /// Give up: the surface must be recreated, or an error reported.
    Fail,
}

/// Number of consecutive `Lost` results after which reconfiguring is
/// abandoned and [`RenderError::SurfaceLost`] is reported.
pub const MAX_CONSECUTIVE_LOST: u32 = 2;

/// The acquisition policy. `consecutive_lost` counts `Lost` results in a
/// row, including this one.
///
/// | status | action |
/// |---|---|
/// | Success | render |
/// | Suboptimal | render, then reconfigure |
/// | Timeout, Occluded | skip the frame |
/// | Outdated | reconfigure and retry |
/// | Lost | reconfigure and retry; fail after 2 in a row |
/// | Validation | fail |
pub fn acquire_action(status: AcquireStatus, consecutive_lost: u32) -> AcquireAction {
    match status {
        AcquireStatus::Success => AcquireAction::Render,
        AcquireStatus::Suboptimal => AcquireAction::RenderThenReconfigure,
        AcquireStatus::Timeout | AcquireStatus::Occluded => AcquireAction::Skip,
        AcquireStatus::Outdated => AcquireAction::ReconfigureAndRetry,
        AcquireStatus::Lost if consecutive_lost >= MAX_CONSECUTIVE_LOST => AcquireAction::Fail,
        AcquireStatus::Lost => AcquireAction::ReconfigureAndRetry,
        AcquireStatus::Validation => AcquireAction::Fail,
    }
}

/// An acquired surface texture ready to be rendered into.
#[derive(Debug)]
pub struct SurfaceFrame {
    /// The texture; pass it to `Queue::present` after submitting.
    pub texture: wgpu::SurfaceTexture,
    /// A view of the texture.
    pub view: wgpu::TextureView,
    /// Whether the surface should be reconfigured after presenting.
    pub suboptimal: bool,
}

/// The result of [`RenderSurface::acquire`].
#[derive(Debug)]
pub enum AcquireOutcome {
    /// A frame to render.
    Frame(SurfaceFrame),
    /// Nothing to render into this time (timeout, occluded, zero size).
    Skip(AcquireStatus),
}

/// A configured presentation surface.
#[derive(Debug)]
pub struct RenderSurface {
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    consecutive_lost: u32,
}

impl RenderSurface {
    /// Configures `surface` for `context`'s device at `width`×`height`
    /// (zero sizes are allowed; nothing is rendered until resized).
    pub fn new(
        surface: wgpu::Surface<'static>,
        context: &GpuContext,
        width: u32,
        height: u32,
        options: &SurfaceConfig,
    ) -> Result<Self, GpuError> {
        let config = Self::configuration(&surface, context.adapter(), width, height, options)?;
        let mut this = Self {
            surface,
            config,
            consecutive_lost: 0,
        };
        this.reconfigure(context.device());
        Ok(this)
    }

    fn configuration(
        surface: &wgpu::Surface<'_>,
        adapter: &wgpu::Adapter,
        width: u32,
        height: u32,
        options: &SurfaceConfig,
    ) -> Result<wgpu::SurfaceConfiguration, GpuError> {
        let caps = surface.get_capabilities(adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| f.has_srgb_suffix() == options.prefer_srgb)
            .or_else(|| caps.formats.first().copied())
            .ok_or(GpuError::SurfaceUnsupported)?;
        let present_mode = if caps.present_modes.contains(&options.present_mode)
            || matches!(
                options.present_mode,
                wgpu::PresentMode::AutoVsync | wgpu::PresentMode::AutoNoVsync
            ) {
            options.present_mode
        } else {
            wgpu::PresentMode::Fifo
        };
        let alpha_mode = options
            .alpha_mode
            .filter(|m| caps.alpha_modes.contains(m))
            .or_else(|| caps.alpha_modes.first().copied())
            .unwrap_or(wgpu::CompositeAlphaMode::Auto);
        Ok(wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width,
            height,
            present_mode,
            desired_maximum_frame_latency: options.desired_maximum_frame_latency.max(1),
            alpha_mode,
            view_formats: Vec::new(),
            color_space: wgpu::SurfaceColorSpace::Auto,
        })
    }

    /// Re-applies the configuration (no-op while the size is zero).
    pub fn reconfigure(&mut self, device: &wgpu::Device) {
        if self.config.width > 0 && self.config.height > 0 {
            self.surface.configure(device, &self.config);
        }
    }

    /// Changes the size and reconfigures.
    pub fn resize(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        let max = device.limits().max_texture_dimension_2d;
        self.config.width = width.min(max);
        self.config.height = height.min(max);
        self.reconfigure(device);
    }

    /// Replaces the underlying surface (after [`RenderError::SurfaceLost`]
    /// or a device change), keeping size and options.
    pub fn replace(
        &mut self,
        surface: wgpu::Surface<'static>,
        context: &GpuContext,
        options: &SurfaceConfig,
    ) -> Result<(), GpuError> {
        self.config = Self::configuration(
            &surface,
            context.adapter(),
            self.config.width,
            self.config.height,
            options,
        )?;
        self.surface = surface;
        self.consecutive_lost = 0;
        self.reconfigure(context.device());
        Ok(())
    }

    /// Acquires the next texture, applying [`acquire_action`]: outdated or
    /// lost surfaces are reconfigured and retried once within this call.
    pub fn acquire(&mut self, device: &wgpu::Device) -> Result<AcquireOutcome, RenderError> {
        if self.config.width == 0 || self.config.height == 0 {
            return Ok(AcquireOutcome::Skip(AcquireStatus::Occluded));
        }
        for _attempt in 0..2 {
            let result = self.surface.get_current_texture();
            let status = AcquireStatus::of(&result);
            if status == AcquireStatus::Lost {
                self.consecutive_lost += 1;
            } else {
                self.consecutive_lost = 0;
            }
            match acquire_action(status, self.consecutive_lost) {
                AcquireAction::Render | AcquireAction::RenderThenReconfigure => {
                    let (texture, suboptimal) = match result {
                        wgpu::CurrentSurfaceTexture::Success(t) => (t, false),
                        wgpu::CurrentSurfaceTexture::Suboptimal(t) => (t, true),
                        _ => break,
                    };
                    let view = texture
                        .texture
                        .create_view(&wgpu::TextureViewDescriptor::default());
                    return Ok(AcquireOutcome::Frame(SurfaceFrame {
                        texture,
                        view,
                        suboptimal,
                    }));
                }
                AcquireAction::Skip => return Ok(AcquireOutcome::Skip(status)),
                AcquireAction::ReconfigureAndRetry => self.reconfigure(device),
                AcquireAction::Fail => {
                    return Err(if status == AcquireStatus::Lost {
                        RenderError::SurfaceLost
                    } else {
                        RenderError::SurfaceFatal(format!("{status:?}"))
                    });
                }
            }
        }
        // Still outdated/lost after reconfiguring: try again next frame.
        Ok(AcquireOutcome::Skip(AcquireStatus::Outdated))
    }

    /// The surface.
    pub fn surface(&self) -> &wgpu::Surface<'static> {
        &self.surface
    }

    /// The current configuration.
    pub fn configuration_ref(&self) -> &wgpu::SurfaceConfiguration {
        &self.config
    }

    /// The texture format.
    pub fn format(&self) -> wgpu::TextureFormat {
        self.config.format
    }

    /// The size in pixels.
    pub fn size(&self) -> (u32, u32) {
        (self.config.width, self.config.height)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn acquire_policy_table() {
        use AcquireAction as A;
        use AcquireStatus as S;
        assert_eq!(acquire_action(S::Success, 0), A::Render);
        assert_eq!(acquire_action(S::Suboptimal, 0), A::RenderThenReconfigure);
        assert_eq!(acquire_action(S::Timeout, 0), A::Skip);
        assert_eq!(acquire_action(S::Occluded, 0), A::Skip);
        assert_eq!(acquire_action(S::Outdated, 0), A::ReconfigureAndRetry);
        assert_eq!(acquire_action(S::Lost, 1), A::ReconfigureAndRetry);
        assert_eq!(acquire_action(S::Lost, 2), A::Fail);
        assert_eq!(acquire_action(S::Lost, 7), A::Fail);
        assert_eq!(acquire_action(S::Validation, 0), A::Fail);
    }

    #[test]
    fn status_mapping_covers_every_textureless_result() {
        let cases = [
            (wgpu::CurrentSurfaceTexture::Timeout, AcquireStatus::Timeout),
            (
                wgpu::CurrentSurfaceTexture::Occluded,
                AcquireStatus::Occluded,
            ),
            (
                wgpu::CurrentSurfaceTexture::Outdated,
                AcquireStatus::Outdated,
            ),
            (wgpu::CurrentSurfaceTexture::Lost, AcquireStatus::Lost),
            (
                wgpu::CurrentSurfaceTexture::Validation,
                AcquireStatus::Validation,
            ),
        ];
        for (result, status) in &cases {
            assert_eq!(AcquireStatus::of(result), *status);
        }
    }

    #[test]
    fn only_success_states_render() {
        let all = [
            AcquireStatus::Success,
            AcquireStatus::Suboptimal,
            AcquireStatus::Timeout,
            AcquireStatus::Occluded,
            AcquireStatus::Outdated,
            AcquireStatus::Lost,
            AcquireStatus::Validation,
        ];
        for status in all {
            for lost in 0..4 {
                let renders = matches!(
                    acquire_action(status, lost),
                    AcquireAction::Render | AcquireAction::RenderThenReconfigure
                );
                assert_eq!(
                    renders,
                    matches!(status, AcquireStatus::Success | AcquireStatus::Suboptimal)
                );
            }
        }
    }
}
