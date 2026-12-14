//! Frame hooks: application code that runs inside a frame's command
//! encoder, before and after the main pass (compute passes, extra render
//! passes, post-processing).

use std::any::Any;

use crate::handle::{BufferHandle, MeshHandle, TextureHandle};
use crate::renderer::Mirrors;
use crate::scene::Scene;
use crate::upload::UploadQueue;

/// Everything a hook needs to record GPU work for the current frame.
///
/// Buffer and texture writes must go through [`FrameContext::uploads`]
/// (never the queue directly); they are performed before the frame's
/// command buffer executes.
pub struct FrameContext<'a> {
    /// The device.
    pub device: &'a wgpu::Device,
    /// The frame's command encoder.
    pub encoder: &'a mut wgpu::CommandEncoder,
    /// Staging for buffer/texture writes.
    pub uploads: &'a mut UploadQueue,
    /// The final output (the [`FrameTarget`](crate::FrameTarget)'s view).
    pub output_view: &'a wgpu::TextureView,
    /// Format of `output_view`.
    pub output_format: wgpu::TextureFormat,
    /// Output width in pixels.
    pub width: u32,
    /// Output height in pixels.
    pub height: u32,
    /// The view the main pass renders into: `output_view`, or the
    /// intermediate texture when
    /// [`FrameHooks::intermediate_format`] returns a format (sampleable,
    /// single-sampled; MSAA is resolved into it).
    pub scene_color: &'a wgpu::TextureView,
    /// Format of `scene_color`.
    pub scene_color_format: wgpu::TextureFormat,
    /// Identity of `scene_color`: equal values mean the same view, so a
    /// bind group referencing `scene_color` can be cached and re-created
    /// only when this changes (see
    /// [`FullscreenPass::bind_group`](crate::FullscreenPass::bind_group)).
    ///
    /// It changes whenever the engine-owned intermediate texture is
    /// re-created (first use, resize, intermediate format or sample-count
    /// change, [`Renderer::trim`](crate::Renderer::trim), device loss) and
    /// on every frame that renders the main pass straight into the
    /// caller's target, whose view the renderer cannot track (a surface
    /// hands out a new texture every frame). It never repeats a value for
    /// a different view during the renderer's lifetime.
    pub scene_color_generation: u64,
    /// The frame globals bind group (`@group(0)` of every material).
    pub frame_globals: &'a wgpu::BindGroup,
    /// Layout of `frame_globals`, for application pipelines that want to
    /// read the frame globals (visible to vertex, fragment and compute).
    pub frame_globals_layout: &'a wgpu::BindGroupLayout,
    /// The scene being rendered.
    pub scene: &'a Scene,
    /// Time passed to [`Renderer::set_time`](crate::Renderer::set_time),
    /// in seconds.
    pub time_seconds: f32,
    /// Number of frames encoded by the renderer before this one.
    pub frame_index: u64,
    pub(crate) mirrors: &'a Mirrors,
}

impl FrameContext<'_> {
    /// The GPU buffer of a scene storage buffer (usage `STORAGE |
    /// COPY_DST`, so compute passes may also write it).
    pub fn storage_buffer(&self, handle: BufferHandle) -> Option<&wgpu::Buffer> {
        self.mirrors.buffer(handle)
    }

    /// The view of a scene texture.
    pub fn texture_view(&self, handle: TextureHandle) -> Option<&wgpu::TextureView> {
        self.mirrors.texture_view(handle)
    }

    /// The vertex buffer of a scene mesh (usage `VERTEX | COPY_DST`).
    pub fn vertex_buffer(&self, handle: MeshHandle) -> Option<&wgpu::Buffer> {
        self.mirrors.vertex_buffer(handle)
    }
}

/// Application callbacks invoked while a frame is encoded. All methods
/// have no-op defaults.
///
/// Hooks are `'static` ([`Any`]), so hooks installed in an
/// [`Engine`](crate::Engine) stay reachable by their concrete type through
/// [`Engine::hooks`](crate::Engine::hooks) and
/// [`Engine::hooks_mut`](crate::Engine::hooks_mut).
pub trait FrameHooks: Any {
    /// If `Some(format)`, the main pass renders into an engine-owned
    /// intermediate texture of that format (exposed as
    /// [`FrameContext::scene_color`]) and [`FrameHooks::after_main_pass`]
    /// is responsible for writing the final output, e.g. with a
    /// [`FullscreenPass`](crate::FullscreenPass).
    fn intermediate_format(&self) -> Option<wgpu::TextureFormat> {
        None
    }

    /// Called after per-frame data is staged and before the main pass
    /// (compute passes, shadow passes, …).
    fn before_main_pass(&mut self, _ctx: &mut FrameContext<'_>) {}

    /// Called after the main pass (post-processing, overlays, …).
    fn after_main_pass(&mut self, _ctx: &mut FrameContext<'_>) {}
}

/// Hooks that do nothing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NoHooks;

impl FrameHooks for NoHooks {}
