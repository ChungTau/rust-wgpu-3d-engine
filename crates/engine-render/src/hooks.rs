//! Frame hooks: application code that runs inside a frame's command
//! encoder, before and after the main pass (compute passes, extra render
//! passes, post-processing).

use std::any::Any;

use crate::handle::{BufferHandle, MeshHandle, TextureHandle};
use crate::renderer::Mirrors;
use crate::scene::Scene;
use crate::upload::UploadQueue;

/// A point in a frame where [`FrameHooks::encode_stage`] records into a
/// command buffer of its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum FrameStage {
    /// After [`FrameHooks::before_main_pass`], before the main pass.
    BeforeMainPass = 1,
    /// After the main pass (and its MSAA resolve), before
    /// [`FrameHooks::after_main_pass`].
    AfterMainPass = 2,
    /// After [`FrameHooks::after_main_pass`]: the frame's last work.
    AfterFrame = 4,
}

impl FrameStage {
    /// Every stage, in frame order.
    pub const ALL: [FrameStage; 3] = [
        FrameStage::BeforeMainPass,
        FrameStage::AfterMainPass,
        FrameStage::AfterFrame,
    ];

    /// The stage with this numeric value, if any.
    pub const fn from_u32(value: u32) -> Option<Self> {
        match value {
            1 => Some(Self::BeforeMainPass),
            2 => Some(Self::AfterMainPass),
            4 => Some(Self::AfterFrame),
            _ => None,
        }
    }
}

/// A set of [`FrameStage`]s.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct FrameStages(u32);

impl FrameStages {
    /// No stage: the frame is one command buffer.
    pub const NONE: Self = Self(0);
    /// Every stage.
    pub const ALL: Self = Self(7);

    /// The stages whose values are set in `bits`; other bits are ignored.
    pub const fn from_bits(bits: u32) -> Self {
        Self(bits & Self::ALL.0)
    }

    /// The stages as a mask of [`FrameStage`] values.
    pub const fn bits(self) -> u32 {
        self.0
    }

    /// This set and `stage`.
    pub const fn with(self, stage: FrameStage) -> Self {
        Self(self.0 | stage as u32)
    }

    /// Whether `stage` is in the set.
    pub const fn contains(self, stage: FrameStage) -> bool {
        self.0 & stage as u32 != 0
    }

    /// Whether the set is empty.
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

/// Everything a hook needs to record GPU work for the current frame.
///
/// Buffer and texture writes must go through [`FrameContext::uploads`]
/// (never the queue directly); they are performed before the frame's
/// command buffers execute.
///
/// # Hooks are trusted code
///
/// [`FrameHooks`] are a trusted extension of the renderer, not a sandbox.
/// The device they are given also gives them its queue (wgpu's
/// `Device::queue`), so nothing stops a hook from writing or submitting
/// outside the frame, or from keeping GPU objects past it. The rules above
/// are a contract the hook keeps; a host's guarantees about what is
/// submitted when (such as the Apple host's admission gate and its
/// counters) assume it and do not cover a hook that breaks it. Code that
/// must not have that power should use the scene API only, without hooks.
pub struct FrameContext<'a> {
    /// The device (and through it, its queue: see
    /// [Hooks are trusted code](FrameContext#hooks-are-trusted-code)).
    pub device: &'a wgpu::Device,
    /// The command encoder to record into: the frame's, or in
    /// [`FrameHooks::encode_stage`] a new encoder of the stage alone, whose
    /// command buffer is submitted between the frame's others.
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

    /// The stages that [`FrameHooks::encode_stage`] records this frame.
    /// Asked once per frame, before `before_main_pass` is called. Each stage
    /// splits the frame: the work before it, the stage and the work after it
    /// are separate command buffers, submitted in that order by one submit
    /// (so only [`Renderer::encode_frame`](crate::Renderer::encode_frame)
    /// accepts hooks with stages).
    fn stages(&mut self) -> FrameStages {
        FrameStages::NONE
    }

    /// Records `stage` into `ctx.encoder`, a command encoder used for this
    /// stage alone. This is where work recorded outside wgpu's encoding API
    /// goes (for example native Metal through
    /// [`wgpu::CommandEncoder::as_hal_mut`], which wgpu does not allow on an
    /// encoder that wgpu calls recorded into). An error drops the whole
    /// frame: nothing it recorded is submitted.
    fn encode_stage(
        &mut self,
        _stage: FrameStage,
        _ctx: &mut FrameContext<'_>,
    ) -> Result<(), String> {
        Ok(())
    }

    /// The frame last encoded was dropped: none of its command buffers will
    /// run. Called by owners that drop frames (the iOS host's painter);
    /// [`Renderer`](crate::Renderer) itself never drops one.
    fn frame_dropped(&mut self) {}

    /// The device was lost: forget the GPU objects created on it. Called by
    /// owners that rebuild devices (the iOS host's painter).
    fn device_lost(&mut self) {}
}

/// Hooks that do nothing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NoHooks;

impl FrameHooks for NoHooks {}
