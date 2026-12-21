//! Render targets and the renderer's transient attachments.

use std::collections::VecDeque;

use crate::scope;

#[path = "target_pool.rs"]
mod pool;
pub use pool::{AttachmentAction, AttachmentIdleStatus, AttachmentPoolReport};
pub(crate) use pool::{AttachmentPlan, PoolAccess};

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

/// A validated collection of engine-owned attachment views.
#[derive(Default)]
pub(crate) struct AttachmentSet {
    pub key: Option<AttachmentKey>,
    /// Sample count actually in use (≤ requested).
    pub samples: u32,
    pub msaa: Option<wgpu::TextureView>,
    pub depth: Option<wgpu::TextureView>,
    /// Separate view of the same allocation for depth-only sampling.
    pub depth_sampled: Option<wgpu::TextureView>,
    pub intermediate: Option<wgpu::TextureView>,
    pub oit: Option<(wgpu::TextureView, wgpu::TextureView)>,
    proof: pool::SubmissionProof,
}

/// Owns the current attachments and at most one optional spare set.
#[derive(Default)]
pub(crate) struct Attachments {
    pub active: AttachmentSet,
    idle: Option<AttachmentSet>,
    idle_cap: u64,
    action: AttachmentAction,
    idle_status: AttachmentIdleStatus,
    allocations: u64,
    hits: u64,
    oit_allocations: u64,
    budget_evictions: u64,
    /// Recent OIT validation rejections, independent of individual sets.
    oit_rejections: VecDeque<AttachmentKey>,
    #[cfg(all(test, feature = "experimental-metal"))]
    pub oit_test: OitTestState,
    /// Changes whenever an active view changes, including reactivation.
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
/// [`AttachmentSet::create`], without allocating full-size attachments.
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

impl AttachmentSet {
    /// Builds a complete set before replacing any of the current views.
    fn create(device: &wgpu::Device, key: AttachmentKey) -> Result<Self, String> {
        let mut set = Self::default();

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
                set.msaa = msaa;
                set.depth = depth;
                set.depth_sampled = depth_sampled;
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
            set.intermediate = Some(view);
        }
        set.samples = samples;
        set.key = Some(key);
        Ok(set)
    }
}

impl Attachments {
    /// Creates an optional OIT pair. A validation rejection leaves the
    /// validated base attachments usable for sorted transparency.
    fn create_oit(
        &mut self,
        device: &wgpu::Device,
        key: AttachmentKey,
        samples: u32,
    ) -> Result<Option<(wgpu::TextureView, wgpu::TextureView)>, String> {
        let rejection_key = Self::oit_key(key, samples);
        if self.oit_rejections.contains(&rejection_key) {
            return Ok(None);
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
            return Ok(None);
        }
        self.oit_allocations = self.oit_allocations.saturating_add(1);
        Ok(Some((accum, reveal)))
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

    #[cfg(all(target_os = "macos", feature = "experimental-metal"))]
    #[test]
    fn oit_rejection_follows_the_attachment_key_across_an_idle_hit() {
        let context = match crate::GpuContext::new_headless(&crate::GpuConfig::default()) {
            Ok(context) => context,
            Err(crate::GpuError::NoAdapter(_) | crate::GpuError::RequestDevice(_))
                if !std::env::var("W3D_REQUIRE_GPU").is_ok_and(|value| value == "1") =>
            {
                return;
            }
            Err(error) => panic!("test GPU context: {error}"),
        };
        let device = context.device();
        let a = AttachmentKey {
            width: 8,
            height: 8,
            color: wgpu::TextureFormat::Rgba8UnormSrgb,
            requested_samples: 1,
            depth: Some(wgpu::TextureFormat::Depth32Float),
            depth_usage: TRANSIENT,
            intermediate: None,
        };
        let b = AttachmentKey { width: 12, ..a };
        let mut attachments = Attachments::default();
        attachments.set_idle_cap(65536);
        attachments.oit_test.reject_revealage = true;
        let plan = attachments.plan(a, true, PoolAccess::Ordered);
        assert!(!attachments.ensure(device, plan).unwrap().oit);
        assert_eq!(attachments.oit_test.attempts, 1);
        // The views have not been encoded in this unit test. Mark the set
        // eligible to exercise the ownership swap and rejection cache.
        attachments.recorded(PoolAccess::Ordered);
        attachments.submitted();

        attachments.oit_test.reject_revealage = false;
        let plan = attachments.plan(b, true, PoolAccess::Ordered);
        assert!(attachments.ensure(device, plan).unwrap().oit);
        assert_eq!(attachments.oit_test.attempts, 2);
        attachments.recorded(PoolAccess::Ordered);
        attachments.submitted();

        let plan = attachments.plan(a, true, PoolAccess::Ordered);
        assert_eq!(plan.additional_bytes(), Some(0));
        assert!(!attachments.ensure(device, plan).unwrap().oit);
        assert_eq!(attachments.report().action, AttachmentAction::Reused);
        assert_eq!(attachments.oit_test.attempts, 2);
        let plan = attachments.plan(b, true, PoolAccess::Ordered);
        assert_eq!(plan.additional_bytes(), Some(0));
        assert!(attachments.ensure(device, plan).unwrap().oit);
        assert_eq!(attachments.report().action, AttachmentAction::Reused);
        assert_eq!(attachments.oit_test.attempts, 2);
    }
}
