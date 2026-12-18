//! Render targets and the renderer's transient attachments.

use std::collections::VecDeque;

use crate::scope;

/// Where a frame is rendered: a colour view (a surface texture, an
/// [`OffscreenTarget`](crate::OffscreenTarget), or any application texture
/// with `RENDER_ATTACHMENT` usage) plus its format and size.
#[derive(Clone, Copy, Debug)]
pub struct FrameTarget<'a> {
    /// The colour view rendered into (single-sampled).
    pub color_view: &'a wgpu::TextureView,
    /// Format of `color_view`. For non-sRGB formats the built-in shaders
    /// encode sRGB themselves.
    pub format: wgpu::TextureFormat,
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
}

/// Rounds a requested MSAA sample count down to a power of two in 1..=16.
pub fn normalize_sample_count(requested: u32) -> u32 {
    match requested {
        0 | 1 => 1,
        2..=3 => 2,
        4..=7 => 4,
        8..=15 => 8,
        _ => 16,
    }
}

/// Size/format configuration of the transient attachments.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct AttachmentKey {
    pub width: u32,
    pub height: u32,
    /// Format of the main pass colour attachment.
    pub color: wgpu::TextureFormat,
    pub requested_samples: u32,
    pub depth: Option<wgpu::TextureFormat>,
    /// Usage of the depth attachment: [`TRANSIENT`] unless a pass before
    /// the main pass writes it (the depth prepass) or reads it.
    pub depth_usage: wgpu::TextureUsages,
    /// Format of the engine-owned intermediate colour texture, if used.
    pub intermediate: Option<wgpu::TextureFormat>,
}

/// The per-size textures the main pass needs besides the caller's target:
/// MSAA colour, depth and (optionally) an intermediate colour texture.
/// Base attachments are reallocated when the key changes. OIT attachments
/// are allocated on demand at the sample count the base target supports.
#[derive(Default)]
pub(crate) struct Attachments {
    pub key: Option<AttachmentKey>,
    /// Sample count actually in use (≤ requested).
    pub samples: u32,
    pub msaa: Option<wgpu::TextureView>,
    pub depth: Option<wgpu::TextureView>,
    /// The depth buffer's depth aspect, for sampling (only when its usage
    /// includes `TEXTURE_BINDING`).
    pub depth_sampled: Option<wgpu::TextureView>,
    pub intermediate: Option<wgpu::TextureView>,
    /// The order-independent transparency targets (colour sum and
    /// revealage), memoryless where the device allows: they live in tile
    /// memory for the main pass only.
    pub oit: Option<(wgpu::TextureView, wgpu::TextureView)>,
    /// Recent OIT validation rejections, keyed by the target with the actual
    /// sample count in place of the request.
    /// Cleared with the attachments on trim and device invalidation.
    oit_rejections: VecDeque<AttachmentKey>,
    #[cfg(all(test, feature = "experimental-metal"))]
    pub oit_test: OitTestState,
    /// Counts reallocations (kept across [`Attachments::clear`]), so bind
    /// groups of the attachments can tell they are stale.
    pub generation: u64,
}

#[cfg(all(test, feature = "experimental-metal"))]
#[derive(Default)]
pub(crate) struct OitTestState {
    pub reject_revealage: bool,
    pub device_error: Option<wgpu::Error>,
    pub attempts: usize,
}

/// A texture's default view; see [`create_texture_with`].
fn create_view(
    device: &wgpu::Device,
    label: &str,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
    samples: u32,
    usage: wgpu::TextureUsages,
) -> (wgpu::TextureView, Option<String>) {
    create_texture_with(
        device,
        label,
        width,
        height,
        format,
        samples,
        usage,
        |texture| texture.create_view(&wgpu::TextureViewDescriptor::default()),
    )
}

/// Creates a texture and what `views` makes of it, all inside one error
/// scope: views of a texture the device rejected are invalid too, and must
/// not raise errors outside the scope (an MSAA probe the device rejects
/// would otherwise reach the uncaptured-error handler).
#[allow(clippy::too_many_arguments)]
fn create_texture_with<R>(
    device: &wgpu::Device,
    label: &str,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
    samples: u32,
    usage: wgpu::TextureUsages,
    views: impl FnOnce(&wgpu::Texture) -> R,
) -> (R, Option<String>) {
    scope::capture(device, || {
        let texture = create_attachment(device, label, width, height, format, samples, usage);
        views(&texture)
    })
}

fn create_attachment(
    device: &wgpu::Device,
    label: &str,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
    samples: u32,
    usage: wgpu::TextureUsages,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: samples,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
        texture_binding_view_dimension: None,
    })
}

/// Usage of attachments that are never sampled, copied or stored:
/// memoryless on tile-based GPUs.
pub(crate) const TRANSIENT: wgpu::TextureUsages =
    wgpu::TextureUsages::RENDER_ATTACHMENT.union(wgpu::TextureUsages::TRANSIENT_ATTACHMENT);

/// The MSAA sample count the device accepts for a colour attachment of
/// `color` and (optionally) a depth attachment of `depth`: `requested`
/// rounded down to a power of two, stepped down (8 → 4 → 2 → 1) while the
/// device rejects a 1×1 probe texture. The same rule as
/// [`Attachments::ensure`], without allocating full-size attachments.
pub(crate) fn probe_sample_count(
    device: &wgpu::Device,
    color: wgpu::TextureFormat,
    depth: Option<wgpu::TextureFormat>,
    requested: u32,
) -> u32 {
    let mut samples = normalize_sample_count(requested);
    while samples > 1 {
        let accepted = std::iter::once(color).chain(depth).all(|format| {
            let (_view, error) = create_view(
                device,
                "engine msaa probe",
                1,
                1,
                format,
                samples,
                TRANSIENT,
            );
            error.is_none()
        });
        if accepted {
            break;
        }
        samples /= 2;
    }
    samples
}

impl Attachments {
    /// Makes the attachments match `key`, stepping the sample count down
    /// (8 → 4 → 2 → 1) when the device rejects a multisampled texture.
    /// Returns `true` if anything was (re)allocated.
    pub(crate) fn ensure(
        &mut self,
        device: &wgpu::Device,
        key: AttachmentKey,
    ) -> Result<bool, String> {
        if self.key == Some(key) {
            return Ok(false);
        }
        self.msaa = None;
        self.depth = None;
        self.depth_sampled = None;
        self.intermediate = None;
        self.oit = None;
        self.key = None;
        self.generation += 1;

        let mut samples = normalize_sample_count(key.requested_samples);
        loop {
            let mut failed = false;
            let mut msaa = None;
            let mut depth = None;
            if samples > 1 {
                let (view, err) = create_view(
                    device,
                    "engine msaa colour",
                    key.width,
                    key.height,
                    key.color,
                    samples,
                    TRANSIENT,
                );
                failed |= err.is_some();
                msaa = Some(view);
            }
            let mut depth_sampled = None;
            if let (false, Some(format)) = (failed, key.depth) {
                let sampled = key
                    .depth_usage
                    .contains(wgpu::TextureUsages::TEXTURE_BINDING);
                let ((view, sampled_view), err) = create_texture_with(
                    device,
                    "engine depth",
                    key.width,
                    key.height,
                    format,
                    samples,
                    key.depth_usage,
                    |texture| {
                        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
                        let sampled_view = sampled.then(|| {
                            texture.create_view(&wgpu::TextureViewDescriptor {
                                label: Some("engine depth (sampled)"),
                                aspect: wgpu::TextureAspect::DepthOnly,
                                ..Default::default()
                            })
                        });
                        (view, sampled_view)
                    },
                );
                failed |= err.is_some();
                depth = Some(view);
                depth_sampled = sampled_view;
            }
            if !failed {
                self.msaa = msaa;
                self.depth = depth;
                self.depth_sampled = depth_sampled;
                break;
            }
            if samples == 1 {
                return Err(format!(
                    "cannot create {}x{} attachments for {:?}",
                    key.width, key.height, key.color
                ));
            }
            samples /= 2;
        }
        if let Some(format) = key.intermediate {
            let (view, err) = create_view(
                device,
                "engine intermediate colour",
                key.width,
                key.height,
                format,
                1,
                wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
            );
            if let Some(err) = err {
                return Err(err);
            }
            self.intermediate = Some(view);
        }
        self.samples = samples;
        self.key = Some(key);
        Ok(true)
    }

    /// Creates the optional OIT attachments after the base attachments are
    /// ready. A validation rejection leaves the base attachments available
    /// for sorted transparency at the same sample count.
    pub(crate) fn ensure_oit(
        &mut self,
        device: &wgpu::Device,
        key: AttachmentKey,
    ) -> Result<bool, String> {
        if self.oit.is_some() {
            return Ok(true);
        }
        let samples = self.samples;
        let rejection_key = AttachmentKey {
            requested_samples: samples,
            ..key
        };
        if self.oit_rejections.contains(&rejection_key) {
            return Ok(false);
        }
        #[cfg(all(test, feature = "experimental-metal"))]
        let (reject_revealage, injected_device_error) = {
            self.oit_test.attempts += 1;
            (
                self.oit_test.reject_revealage,
                self.oit_test.device_error.take(),
            )
        };
        #[cfg(not(all(test, feature = "experimental-metal")))]
        let reject_revealage = false;

        let reveal_width = if reject_revealage { 0 } else { key.width };
        let create_view = |label, width, format| {
            create_attachment(device, label, width, key.height, format, samples, TRANSIENT)
                .create_view(&wgpu::TextureViewDescriptor::default())
        };
        let ((accum, reveal), [validation, oom, internal]) = scope::capture_errors(device, || {
            (
                create_view(
                    "engine transparency accumulation",
                    key.width,
                    crate::pipeline::OIT_ACCUM_FORMAT,
                ),
                create_view(
                    "engine transparency revealage",
                    reveal_width,
                    crate::pipeline::OIT_REVEAL_FORMAT,
                ),
            )
        });
        // Creating a view of a texture that failed allocation can also
        // raise validation. Treat the backend failure as the root cause.
        let device_error = oom.or(internal);
        #[cfg(all(test, feature = "experimental-metal"))]
        let device_error = device_error.or(injected_device_error);
        if let Some(error) = device_error {
            return Err(error.to_string());
        }
        if validation.is_some() {
            // Live resize can produce arbitrary target sizes. Keep a small
            // cache so revisiting one does not cause repeated GPU allocations.
            const REJECTION_LIMIT: usize = 8;
            if self.oit_rejections.len() == REJECTION_LIMIT {
                self.oit_rejections.pop_front();
            }
            self.oit_rejections.push_back(rejection_key);
            return Ok(false);
        }
        self.oit = Some((accum, reveal));
        Ok(true)
    }

    pub(crate) fn clear(&mut self) {
        *self = Self {
            generation: self.generation,
            ..Self::default()
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sample_counts_round_down_to_powers_of_two() {
        let pairs = [
            (0, 1),
            (1, 1),
            (2, 2),
            (3, 2),
            (4, 4),
            (5, 4),
            (8, 8),
            (12, 8),
            (16, 16),
            (64, 16),
        ];
        for (requested, expected) in pairs {
            assert_eq!(normalize_sample_count(requested), expected, "{requested}");
        }
    }
}
