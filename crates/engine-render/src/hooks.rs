//! Frame hooks: application code that runs inside a frame's command
//! encoder, before and after the main pass (compute passes, extra render
//! passes, post-processing).

use std::any::Any;

use crate::error::RenderError;
use crate::ext;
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
/// # Restricted by default
///
/// The context hands out no wgpu object: resources are created through
/// [`FrameContext::gpu`], commands are recorded through
/// [`FrameContext::encoder`] (the engine's encoder, which the host finishes
/// and submits) and buffer/texture writes are staged through
/// [`FrameContext::uploads`], performed before the frame's command buffers
/// execute. Engine resources (the output, the scene colour, the frame
/// globals, scene buffers and textures) are opaque [`ext`] references.
///
/// This matters because in wgpu every object — a view, a bind group, an
/// encoder — leads back to its device and that device's queue in safe Rust
/// (see [`ext`](crate::ext#why-no-wgpu-object)). Safe hook code therefore
/// cannot reach the engine's device or queue, and cannot submit, present,
/// write the queue, poll or wait on them outside the host's frame: a host's
/// guarantees about what is submitted on its queue when (such as the Apple
/// host's admission gate and its counters) hold for it. It is not a sandbox:
/// a hook can still create invalid resources (a device error, fatal to a
/// host), panic, spend GPU time, or make a Metal queue or wgpu device of its
/// own and wrap that device's objects with the safe `adopt_*` methods (a
/// device mismatch, a device error), which the host does not police.
///
/// Hooks that need raw wgpu opt in with `unsafe {` [`FrameContext::trusted`]
/// `}` and keep its contract. A crate with `#![forbid(unsafe_code)]` cannot,
/// so its hooks are restricted by construction.
pub struct FrameContext<'a> {
    /// Creates resources on the engine's device; its
    /// [`generation`](ext::Gpu::generation) changes with the device (compare
    /// it to know when to re-create what the hook keeps).
    pub gpu: ext::Gpu<'a>,
    /// Records into the frame's command encoder, or in
    /// [`FrameHooks::encode_stage`] a new encoder of the stage alone, whose
    /// command buffer is submitted between the frame's others.
    pub encoder: ext::Recorder<'a>,
    /// Stages buffer/texture writes.
    pub uploads: ext::Staging<'a>,
    /// The final output (the [`FrameTarget`](crate::FrameTarget)'s view).
    pub output_view: ext::TextureViewRef<'a>,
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
    pub scene_color: ext::TextureViewRef<'a>,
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
    pub frame_globals: ext::BindGroupRef<'a>,
    /// Layout of `frame_globals`, for application pipelines that want to
    /// read the frame globals (visible to vertex, fragment and compute).
    pub frame_globals_layout: ext::BindGroupLayoutRef<'a>,
    /// The scene being rendered.
    pub scene: &'a Scene,
    /// Time passed to [`Renderer::set_time`](crate::Renderer::set_time),
    /// in seconds.
    pub time_seconds: f32,
    /// Number of frames encoded by the renderer before this one.
    pub frame_index: u64,
    pub(crate) mirrors: &'a Mirrors,
}

impl std::fmt::Debug for FrameContext<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FrameContext")
            .field("generation", &self.gpu.generation())
            .field("output_format", &self.output_format)
            .field("width", &self.width)
            .field("height", &self.height)
            .field("scene_color_format", &self.scene_color_format)
            .field("scene_color_generation", &self.scene_color_generation)
            .field("frame_index", &self.frame_index)
            .finish_non_exhaustive()
    }
}

impl<'a> FrameContext<'a> {
    /// The GPU buffer of a scene storage buffer (usage `STORAGE |
    /// COPY_DST`, so compute passes may also write it).
    pub fn storage_buffer(&self, handle: BufferHandle) -> Option<ext::BufferRef<'a>> {
        let generation = self.gpu.generation();
        self.mirrors
            .buffer(handle)
            .map(|raw| ext::BufferRef::new(raw, generation))
    }

    /// The view of a scene texture.
    pub fn texture_view(&self, handle: TextureHandle) -> Option<ext::TextureViewRef<'a>> {
        let generation = self.gpu.generation();
        self.mirrors
            .texture_view(handle)
            .map(|raw| ext::TextureViewRef::new(raw, generation))
    }

    /// The vertex buffer of a scene mesh (usage `VERTEX | COPY_DST`).
    pub fn vertex_buffer(&self, handle: MeshHandle) -> Option<ext::BufferRef<'a>> {
        let generation = self.gpu.generation();
        self.mirrors
            .vertex_buffer(handle)
            .map(|raw| ext::BufferRef::new(raw, generation))
    }

    /// The operations refused while the hook ran that it did not take
    /// itself (one per [`ext::Recorder`] and [`ext::Staging`]).
    pub(crate) fn take_refusals(&mut self) -> [Option<RenderError>; 2] {
        [self.encoder.take_error(), self.uploads.take_error()]
    }

    // trusted: begin
    /// The raw wgpu objects of this frame: the trusted extension tier.
    ///
    /// # Safety
    ///
    /// The returned objects lead to the device and its queue (every wgpu
    /// object does; see [`ext`](crate::ext#why-no-wgpu-object)). The caller
    /// promises that, with them and with anything reached from them
    /// (`as_core`, `get_queue`, `as_hal`), it only creates and drops
    /// resources, encodes into the encoder and stages writes in the upload
    /// queue; it never submits, presents, writes the queue, polls, waits or
    /// maps, during the call or later. It keeps no queue. It may keep the
    /// device (a `wgpu::Device` clone, as the [`Renderer`](crate::Renderer)
    /// does) and resources made on it past the call, to use under this same
    /// contract from later hook calls only, and never after
    /// [`FrameHooks::device_lost`](crate::FrameHooks::device_lost) or a
    /// change of [`ext::Gpu::generation`] (another device). A host's unsafe
    /// code (the Apple host's admission gate, its ledger, its `ManuallyDrop`
    /// device, which a kept clone cannot drop) relies on it: breaking it is
    /// outside every guarantee the host makes.
    ///
    /// `unsafe` is the opt-in, so a crate with `#![forbid(unsafe_code)]`
    /// cannot take it:
    ///
    /// ```compile_fail
    /// #![forbid(unsafe_code)]
    /// fn hook(ctx: &mut engine_render::FrameContext<'_>) {
    ///     // SAFETY: never compiled.
    ///     let _frame = unsafe { ctx.trusted() };
    /// }
    /// ```
    ///
    /// ```compile_fail,E0133
    /// fn hook(ctx: &mut engine_render::FrameContext<'_>) {
    ///     let _frame = ctx.trusted();
    /// }
    /// ```
    ///
    /// ```
    /// fn hook(ctx: &mut engine_render::FrameContext<'_>) {
    ///     // SAFETY: only encodes.
    ///     let frame = unsafe { ctx.trusted() };
    ///     frame.encoder.insert_debug_marker("trusted");
    /// }
    /// ```
    #[allow(unsafe_code)]
    pub unsafe fn trusted(&mut self) -> TrustedFrame<'_> {
        TrustedFrame {
            device: self.gpu.device,
            encoder: self.encoder.encoder_mut(),
            uploads: &mut *self.uploads.uploads,
            output_view: self.output_view.raw,
            scene_color: self.scene_color.raw,
            frame_globals: self.frame_globals.raw,
            frame_globals_layout: self.frame_globals_layout.raw,
            mirrors: self.mirrors,
        }
    }
    // trusted: end
}

// trusted: begin
/// The raw wgpu objects of a frame ([`FrameContext::trusted`]).
pub struct TrustedFrame<'a> {
    /// The device (and through it, its queue: see the contract of
    /// [`FrameContext::trusted`]).
    pub device: &'a wgpu::Device,
    /// The command encoder ([`FrameContext::encoder`]'s).
    pub encoder: &'a mut wgpu::CommandEncoder,
    /// The upload queue ([`FrameContext::uploads`]'s).
    pub uploads: &'a mut UploadQueue,
    /// [`FrameContext::output_view`].
    pub output_view: &'a wgpu::TextureView,
    /// [`FrameContext::scene_color`].
    pub scene_color: &'a wgpu::TextureView,
    /// [`FrameContext::frame_globals`].
    pub frame_globals: &'a wgpu::BindGroup,
    /// [`FrameContext::frame_globals_layout`].
    pub frame_globals_layout: &'a wgpu::BindGroupLayout,
    mirrors: &'a Mirrors,
}

impl std::fmt::Debug for TrustedFrame<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TrustedFrame").finish_non_exhaustive()
    }
}

impl<'a> TrustedFrame<'a> {
    /// [`FrameContext::storage_buffer`], raw.
    pub fn storage_buffer(&self, handle: BufferHandle) -> Option<&'a wgpu::Buffer> {
        self.mirrors.buffer(handle)
    }

    /// [`FrameContext::texture_view`], raw.
    pub fn texture_view(&self, handle: TextureHandle) -> Option<&'a wgpu::TextureView> {
        self.mirrors.texture_view(handle)
    }

    /// [`FrameContext::vertex_buffer`], raw.
    pub fn vertex_buffer(&self, handle: MeshHandle) -> Option<&'a wgpu::Buffer> {
        self.mirrors.vertex_buffer(handle)
    }
}
// trusted: end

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
    /// [`wgpu::CommandEncoder::as_hal_mut`] on the encoder of
    /// [`FrameContext::trusted`], which wgpu does not allow on an encoder
    /// that wgpu calls recorded into). An error drops the whole frame:
    /// nothing it recorded is submitted.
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
