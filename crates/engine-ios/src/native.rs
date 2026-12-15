//! Native Metal work in a frame (experimental): [`NativeMetal`], the application's encoders, and
//! [`NativeMetalHooks`], which runs them as stages of an `engine-render` frame.
//!
//! # How it keeps the host's invariants
//!
//! A stage ([`FrameStage`]) is a command buffer of its own: `engine-render` ends the frame's
//! encoder before it and gives the stage a new `wgpu::CommandEncoder`. Here that encoder is used
//! in wgpu's raw mode, which opens its Metal command buffer through wgpu-hal from the observed
//! queue, on the render thread, during the painter's encode: the observer records it like every
//! other buffer of the frame, before any section. The frame's one submit inside the admitted
//! Frame section commits it with the others; a dropped frame lets go of all of them. No buffer of
//! a frame is ever submitted without the others: a failing stage drops the whole frame, which
//! the ledger needs (a buffer of the frame that is neither committed nor let go would keep the
//! surface for the rest of the process).
//!
//! The native code is given encoders, which this module creates on the stage's command buffer and
//! ends itself, and textures, all borrowed for the call. It never gets the command buffer, the
//! queue or the drawable, so it has no public way to commit, enqueue, present, wait or add
//! handlers. After every stage the command buffer must still be unenqueued; anything else is a
//! breach of the contract, which fails the stage (and so drops the frame and removes the hooks).
//! What cannot be checked is a contract ([`NativeMetal`]'s safety section): a native object can
//! still reach private API, or make a command queue of its own from the device.
use engine_render::{FrameContext, FrameHooks, FrameStage, FrameStages};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2::Message;
use objc2_metal::{
    MTLBlitCommandEncoder, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder,
    MTLComputeCommandEncoder, MTLDevice, MTLGPUFamily, MTLPixelFormat, MTLRenderCommandEncoder,
    MTLRenderPassDescriptor, MTLTexture,
};
use wgpu::hal::api::Metal;

/// What the device offers native code, found once per device.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct NativeMetalCaps {
    /// The highest `MTLGPUFamilyAppleN` the device supports (0: none).
    pub apple_family: u32,
    /// Tile shaders and imageblocks: an Apple GPU of family 4 or later, not the simulator.
    pub tile_shaders: bool,
    /// The process runs in the iOS simulator, whose GPU lacks tile shaders, imageblocks and
    /// reading render targets in fragment functions.
    pub simulator: bool,
}

impl NativeMetalCaps {
    fn of(device: &ProtocolObject<dyn MTLDevice>) -> Self {
        let families = [
            (MTLGPUFamily::Apple1, 1),
            (MTLGPUFamily::Apple2, 2),
            (MTLGPUFamily::Apple3, 3),
            (MTLGPUFamily::Apple4, 4),
            (MTLGPUFamily::Apple5, 5),
            (MTLGPUFamily::Apple6, 6),
            (MTLGPUFamily::Apple7, 7),
            (MTLGPUFamily::Apple8, 8),
            (MTLGPUFamily::Apple9, 9),
            (MTLGPUFamily::Apple10, 10),
        ];
        let apple_family = families
            .iter()
            .filter(|(family, _)| device.supportsFamily(*family))
            .map(|(_, n)| *n)
            .max()
            .unwrap_or(0);
        let simulator = cfg!(target_abi = "sim");
        Self {
            apple_family,
            tile_shaders: apple_family >= 4 && !simulator,
            simulator,
        }
    }
}

/// The device, as [`NativeMetal::device_ready`] sees it.
#[derive(Debug)]
pub struct NativeDevice<'a> {
    /// The Metal device. Borrowed for the call: keep only objects created on it.
    pub device: &'a ProtocolObject<dyn MTLDevice>,
    /// What it offers.
    pub caps: NativeMetalCaps,
    /// The pixel format of the scene colour texture ([`NativePass::scene_color`]).
    pub scene_color_format: MTLPixelFormat,
    /// The pixel format of the frame's output texture ([`NativePass::output`]).
    pub output_format: MTLPixelFormat,
}

/// One stage of one frame, as native code sees it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NativeFrameInfo {
    /// The stage.
    pub stage: FrameStage,
    /// Output width in pixels.
    pub width: u32,
    /// Output height in pixels.
    pub height: u32,
    /// Frames encoded by the renderer before this one.
    pub frame_index: u64,
    /// The scene time, in seconds.
    pub time_seconds: f32,
    /// The camera's view matrix, column-major.
    pub view: [f32; 16],
    /// The camera's projection matrix for the output's aspect, column-major (depth 0..1).
    pub projection: [f32; 16],
}

/// The encoder handed out last.
enum Current {
    Render(Retained<ProtocolObject<dyn MTLRenderCommandEncoder>>),
    Compute(Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>),
    Blit(Retained<ProtocolObject<dyn MTLBlitCommandEncoder>>),
}

impl Current {
    fn end(&self) {
        match self {
            Self::Render(encoder) => encoder.endEncoding(),
            Self::Compute(encoder) => encoder.endEncoding(),
            Self::Blit(encoder) => encoder.endEncoding(),
        }
    }
}

/// One stage being encoded: it hands out encoders on the stage's command buffer and the frame's
/// textures, each borrowed until the next call or the end of [`NativeMetal::encode`].
///
/// Each of [`render`](Self::render), [`compute`](Self::compute) and [`blit`](Self::blit) ends the
/// encoder handed out before; the last one is ended when `encode` returns, with an error too, and
/// when the pass is dropped, so also when `encode` panics. Never call `endEncoding` on them.
pub struct NativePass<'a> {
    buffer: &'a ProtocolObject<dyn MTLCommandBuffer>,
    scene_color: &'a ProtocolObject<dyn MTLTexture>,
    output: &'a ProtocolObject<dyn MTLTexture>,
    info: NativeFrameInfo,
    current: Option<Current>,
}

impl std::fmt::Debug for NativePass<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NativePass")
            .field("info", &self.info)
            .finish_non_exhaustive()
    }
}

/// Ends the encoder still open: on the normal path it was ended already (ending is idempotent);
/// when [`NativeMetal::encode`] unwinds, this is what ends it, so Metal never sees an encoder
/// released while active.
impl Drop for NativePass<'_> {
    fn drop(&mut self) {
        self.end_current();
    }
}

impl NativePass<'_> {
    /// The stage and the frame.
    pub fn info(&self) -> &NativeFrameInfo {
        &self.info
    }

    /// The texture the main pass renders into (single-sampled; MSAA was resolved into it). After
    /// the main pass it holds the scene: load it to draw over it. Before the main pass its
    /// contents are undefined, and the main pass clears it.
    pub fn scene_color(&self) -> &ProtocolObject<dyn MTLTexture> {
        self.scene_color
    }

    /// The frame's output texture (the drawable's, through the host): the scene colour texture
    /// unless the hooks post-process into it.
    pub fn output(&self) -> &ProtocolObject<dyn MTLTexture> {
        self.output
    }

    /// Ends the encoder handed out last, if any. Idempotent.
    fn end_current(&mut self) {
        if let Some(current) = self.current.take() {
            current.end();
        }
    }

    /// A render command encoder for `descriptor` (`None` if Metal refused one).
    pub fn render(
        &mut self,
        descriptor: &MTLRenderPassDescriptor,
    ) -> Option<&ProtocolObject<dyn MTLRenderCommandEncoder>> {
        self.end_current();
        let encoder = self.buffer.renderCommandEncoderWithDescriptor(descriptor)?;
        match self.current.insert(Current::Render(encoder)) {
            Current::Render(encoder) => Some(encoder),
            _ => None,
        }
    }

    /// A compute command encoder (`None` if Metal refused one).
    pub fn compute(&mut self) -> Option<&ProtocolObject<dyn MTLComputeCommandEncoder>> {
        self.end_current();
        let encoder = self.buffer.computeCommandEncoder()?;
        match self.current.insert(Current::Compute(encoder)) {
            Current::Compute(encoder) => Some(encoder),
            _ => None,
        }
    }

    /// A blit command encoder (`None` if Metal refused one).
    pub fn blit(&mut self) -> Option<&ProtocolObject<dyn MTLBlitCommandEncoder>> {
        self.end_current();
        let encoder = self.buffer.blitCommandEncoder()?;
        match self.current.insert(Current::Blit(encoder)) {
            Current::Blit(encoder) => Some(encoder),
            _ => None,
        }
    }
}

/// Native Metal work, encoded into stages of a frame. Every call is made on the render thread.
/// Experimental.
///
/// # Safety
///
/// The implementor promises, beyond what the types check:
///
/// * it encodes only into the encoders [`NativePass`] hands out, and does not end them;
/// * it keeps no encoder, texture or pass beyond the call that handed it out;
/// * it reaches no command buffer, command queue or drawable, by any means: it does not commit,
///   enqueue, present, wait or add handlers, and makes no command queue of its own;
/// * it does not block: no waiting for the GPU, a lock the UI thread holds, or the main queue.
///   Shaders and pipeline states are made in [`NativeMetal::device_ready`].
///
/// Breaking the first three would let GPU work escape the host's admission gate or its ledger,
/// which is what keeps an iOS app's GPU work from running in the background and a surface from
/// being freed while in use.
pub unsafe trait NativeMetal: Send + 'static {
    /// The stages to encode this frame.
    fn stages(&mut self) -> FrameStages;

    /// A device is ready, or the frame's pixel formats changed: create (again) the pipeline
    /// states and other objects of the device. Called before the first stage that uses it.
    fn device_ready(&mut self, device: &NativeDevice<'_>);

    /// The device is gone: forget every object created on it.
    fn device_lost(&mut self);

    /// Encodes `stage`. An error drops the whole frame and removes the hooks. A panic is a bug, not a
    /// way to fail a stage: the pass's open encoder is ended while unwinding, and under the host
    /// the render thread catches the panic and poisons the host, as for any painter panic.
    fn encode(&mut self, stage: FrameStage, pass: &mut NativePass<'_>) -> Result<(), String>;

    /// The frame last encoded was dropped: none of its stages will run. Effects on the CPU, such
    /// as bytes written into shared buffers, are not undone.
    fn frame_dropped(&mut self) {}
}

/// Runs a [`NativeMetal`] as the frame hooks of a scene (`SceneClient::set_frame_hooks`).
pub struct NativeMetalHooks<N> {
    native: N,
    /// The device generation (`ext::Gpu::generation`) and formats `device_ready` was last
    /// called for. A generation, not a `wgpu::Device` clone: the hooks keep no device.
    ready: Option<(u64, MTLPixelFormat, MTLPixelFormat)>,
}

impl<N> std::fmt::Debug for NativeMetalHooks<N> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NativeMetalHooks").finish_non_exhaustive()
    }
}

impl<N: NativeMetal> NativeMetalHooks<N> {
    /// Hooks that run `native`.
    pub fn new(native: N) -> Self {
        Self {
            native,
            ready: None,
        }
    }

    /// The native work.
    pub fn native(&self) -> &N {
        &self.native
    }

    /// The native work, mutably.
    pub fn native_mut(&mut self) -> &mut N {
        &mut self.native
    }
}

/// The Metal texture of a wgpu texture, retained.
fn raw_texture(texture: &wgpu::Texture) -> Option<Retained<ProtocolObject<dyn MTLTexture>>> {
    // SAFETY: the texture is alive for the call; the Metal object is only retained, never
    // destroyed through this handle, and the guard is dropped before any other wgpu call.
    let hal = unsafe { texture.as_hal::<Metal>() }?;
    Some(hal.raw_handle().retain())
}

/// The Metal device of a wgpu device, retained.
fn raw_device(device: &wgpu::Device) -> Option<Retained<ProtocolObject<dyn MTLDevice>>> {
    // SAFETY: as for textures: retained, never destroyed through this handle.
    let hal = unsafe { device.as_hal::<Metal>() }?;
    Some(hal.raw_device().clone())
}

fn columns(matrix: engine_core::glam::Mat4) -> [f32; 16] {
    matrix.to_cols_array()
}

impl<N: NativeMetal> FrameHooks for NativeMetalHooks<N> {
    fn stages(&mut self) -> FrameStages {
        self.native.stages()
    }

    fn encode_stage(
        &mut self,
        stage: FrameStage,
        ctx: &mut FrameContext<'_>,
    ) -> Result<(), String> {
        // Device generations are unique in the process, so the generation tells this device
        // apart from every earlier one without keeping a `wgpu::Device` here.
        let generation = ctx.gpu.generation();
        let camera = ctx.scene.camera();
        let aspect = ctx.width as f32 / ctx.height.max(1) as f32;
        let info = NativeFrameInfo {
            stage,
            width: ctx.width,
            height: ctx.height,
            frame_index: ctx.frame_index,
            time_seconds: ctx.time_seconds,
            view: columns(camera.view_matrix()),
            projection: columns(camera.projection_matrix(aspect)),
        };
        // SAFETY: native hooks are the trusted tier. What this function does with the raw
        // frame keeps the contract of `FrameContext::trusted`: it reads the Metal device and
        // textures, encodes into the stage's own command buffer and never ends, commits or hands
        // it out, keeps no wgpu object beyond the call (the device is told apart by its
        // generation), and calls nothing on a queue. The native code's share of that contract
        // is `NativeMetal`'s safety section, which its implementor promised.
        let trusted = unsafe { ctx.trusted() };
        let scene_color =
            raw_texture(trusted.scene_color.texture()).ok_or("not a Metal texture")?;
        let output = raw_texture(trusted.output_view.texture()).ok_or("not a Metal texture")?;
        let formats = (scene_color.pixelFormat(), output.pixelFormat());
        let ready = self
            .ready
            .map(|(generation, color, out)| (generation, (color, out)));
        let same_device = ready.is_some_and(|(ready, _)| ready == generation);
        if !same_device || ready.map(|(_, f)| f) != Some(formats) {
            if !same_device && self.ready.take().is_some() {
                self.native.device_lost();
            }
            let device = raw_device(trusted.device).ok_or("not a Metal device")?;
            self.native.device_ready(&NativeDevice {
                device: &device,
                caps: NativeMetalCaps::of(&device),
                scene_color_format: formats.0,
                output_format: formats.1,
            });
            self.ready = Some((generation, formats.0, formats.1));
        }
        let native = &mut self.native;
        // SAFETY: the encoder is the stage's own, used for nothing else (wgpu's raw mode; it
        // opens the Metal command buffer through wgpu-hal from the observed queue). The command
        // buffer is never ended, committed or handed out here; every encoder made on it is ended
        // before the closure returns; `finish` ends the buffer.
        let encoded = unsafe {
            trusted.encoder.as_hal_mut::<Metal, _, _>(|hal| {
                let buffer = hal
                    .and_then(|hal| hal.raw_command_buffer())
                    .ok_or("no Metal command buffer")?;
                let mut pass = NativePass {
                    buffer,
                    scene_color: &scene_color,
                    output: &output,
                    info,
                    current: None,
                };
                // If `encode` panics, dropping `pass` while unwinding ends its open encoder.
                let encoded = native.encode(stage, &mut pass);
                pass.end_current();
                // The contract, as far as it can be checked: nothing enqueued the buffer.
                if buffer.status() != MTLCommandBufferStatus::NotEnqueued {
                    return Err("native code enqueued or committed its command buffer".to_owned());
                }
                encoded
            })
        };
        encoded
    }

    fn frame_dropped(&mut self) {
        self.native.frame_dropped();
    }

    fn device_lost(&mut self) {
        if self.ready.take().is_some() {
            self.native.device_lost();
        }
    }
}
