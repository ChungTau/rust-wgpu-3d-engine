//! The restricted extension API: what [`FrameHooks`](crate::FrameHooks) (and
//! other extension code a host runs inside its frames) use to create GPU
//! resources, record commands and stage writes without being handed a wgpu
//! object.
//!
//! # Why no wgpu object
//!
//! In wgpu 31 every wgpu object leads back to its device and that device's
//! queue in safe Rust: `as_core()` on a texture, view, sampler, bind group,
//! layout, pipeline, shader module or encoder gives the `wgpu_core` object, whose `ParentDevice::device()` gives
//! the device, whose `get_queue()` gives the queue, and `wgpu::Queue::from_core`
//! makes a `wgpu::Queue` of it. So code that holds *any* wgpu object can
//! submit, write the queue or poll, outside the frame and past a host's
//! admission gate.
//!
//! This module hands out none. [`Gpu`] creates resources, [`Recorder`]
//! records into the encoder the engine owns, [`Staging`] stages writes
//! through the engine's upload path, and resources are opaque handles
//! ([`Buffer`], [`TextureView`], [`BindGroup`], …; borrowed engine resources
//! as [`BufferRef`], [`TextureViewRef`], …) whose fields are private and
//! that have no safe accessor of the wgpu object they wrap. What they do
//! hand out is plain data (formats, usages, descriptors without objects,
//! [`wgpu::Features`], [`wgpu::Limits`]).
//!
//! Wrapping goes one way only: wrapping a wgpu object (`Gpu::new`,
//! `Recorder::new`, `BufferRef::new` and the other references' `new`, the
//! `adopt_*` methods, [`UploadQueue::staging`]) is safe,
//! because only code that already holds the object can do it; unwrapping
//! (`as_raw`, [`FrameContext::trusted`](crate::FrameContext::trusted)) is
//! `unsafe`, so a crate with `#![forbid(unsafe_code)]` is restricted by
//! construction.
//!
//! # Three tiers
//!
//! | Tier | Who | Gets | Guarantee |
//! |---|---|---|---|
//! | Owner | the code that made the device: [`Engine`](crate::Engine), [`GpuContext`](crate::GpuContext), [`Renderer`](crate::Renderer)'s caller, a host | device and queue | it is the gate |
//! | Restricted (default) | safe hook code | this module | cannot reach the engine's device or queue |
//! | Trusted | `unsafe { ctx.trusted() }`, `unsafe { handle.as_raw() }` | raw wgpu | keeps the contract of [`FrameContext::trusted`](crate::FrameContext::trusted) |
//!
//! Restricted is not a sandbox. What it guarantees is that safe code cannot
//! reach the engine's wgpu device or queue, so it cannot submit, write the
//! queue, poll or wait on them outside the host's frame. Restricted code
//! can still create invalid resources (a device error, which a host treats
//! as fatal), panic, or use a lot of CPU and GPU time. Nor does it stop
//! code from making GPU objects of its own: a Metal command queue of its
//! own (with `objc2-metal`, say), or a wgpu instance and device of its own,
//! whose objects it may wrap with the safe `adopt_*` methods and the
//! references' `new` (they reach wgpu as a device mismatch, a device error).
//! The host does not police that.
//!
//! # Device generations
//!
//! Every handle carries the generation of the device it was made on (see
//! [`next_generation`]). [`Gpu`], [`Recorder`], [`Staging`] and the passes
//! compare it with theirs: a handle of an earlier device (kept across device
//! loss) is refused — nothing is recorded or staged and a
//! [`RenderError::Extension`] is reported — instead of reaching wgpu as a
//! device mismatch, which would halt the host.
//!
//! # Not available yet
//!
//! Render bundles, indirect draws, query sets and timestamps, buffer mapping
//! and readback, texture copies, mesh and ray-tracing pipelines, and
//! immediates. Code that needs them uses the trusted tier.
//!
//! # What restricted code cannot reach
//!
//! The frame context has no device (each example below is paired with the
//! one-line change that compiles):
//!
//! ```compile_fail,E0609
//! fn hook(ctx: &mut engine_render::FrameContext<'_>) {
//!     let _device = ctx.device;
//! }
//! ```
//!
//! ```
//! fn hook(ctx: &mut engine_render::FrameContext<'_>) {
//!     let _gpu = ctx.gpu;
//! }
//! ```
//!
//! [`Gpu`] has no queue:
//!
//! ```compile_fail,E0599
//! fn hook(ctx: &mut engine_render::FrameContext<'_>) {
//!     let _queue = ctx.gpu.queue();
//! }
//! ```
//!
//! ```
//! fn hook(ctx: &mut engine_render::FrameContext<'_>) {
//!     let _features = ctx.gpu.features();
//! }
//! ```
//!
//! The recorder and the engine's views are not wgpu objects:
//!
//! ```compile_fail,E0599
//! fn hook(ctx: &mut engine_render::FrameContext<'_>) {
//!     let _core = ctx.encoder.as_core();
//! }
//! ```
//!
//! ```
//! fn hook(ctx: &mut engine_render::FrameContext<'_>) {
//!     let _generation = ctx.encoder.generation();
//! }
//! ```
//!
//! ```compile_fail,E0599
//! fn hook(ctx: &mut engine_render::FrameContext<'_>) {
//!     let _core = ctx.scene_color.as_core();
//! }
//! ```
//!
//! ```
//! fn hook(ctx: &mut engine_render::FrameContext<'_>) {
//!     let _generation = ctx.scene_color.generation();
//! }
//! ```
//!
//! The route from a wgpu object to the queue does not start at a handle
//! (the second example is that route, in safe Rust, from a raw view):
//!
//! ```compile_fail,E0599
//! use engine_render::wgpu::wgc::resource::ParentDevice;
//!
//! fn queue(view: &engine_render::ext::TextureView) -> Option<engine_render::wgpu::Queue> {
//!     Some(engine_render::wgpu::Queue::from_core(view.as_core()?.device().get_queue()?))
//! }
//! ```
//!
//! ```
//! use engine_render::wgpu::wgc::resource::ParentDevice;
//!
//! fn queue(view: &engine_render::wgpu::TextureView) -> Option<engine_render::wgpu::Queue> {
//!     Some(engine_render::wgpu::Queue::from_core(view.as_core()?.device().get_queue()?))
//! }
//! ```
//!
//! A handle's wgpu object is private; the way to it is `unsafe`:
//!
//! ```compile_fail,E0616
//! fn raw(buffer: &engine_render::ext::Buffer) -> &engine_render::wgpu::Buffer {
//!     &buffer.raw
//! }
//! ```
//!
//! ```
//! fn raw(buffer: &engine_render::ext::Buffer) -> &engine_render::wgpu::Buffer {
//!     // SAFETY: only shows that the trusted path compiles.
//!     unsafe { buffer.as_raw() }
//! }
//! ```

use std::num::NonZeroU64;
use std::ops::{Bound, Range, RangeBounds};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::error::{RenderError, ShaderError};
use crate::scope;
use crate::shader::validate_wgsl;
use crate::upload::{TextureRegion, UploadQueue};

/// The most colour attachments a [`RenderPassDesc`] may have.
pub const MAX_COLOR_ATTACHMENTS: usize = 8;

static NEXT_GENERATION: AtomicU64 = AtomicU64::new(1);

/// A device generation no other call in this process has returned (never
/// 0). Owners stamp each device they create with one and pass it to
/// [`Gpu::new`], [`Recorder::new`] and [`UploadQueue::staging`]; the
/// [`Renderer`](crate::Renderer) does so for its hooks
/// ([`Renderer::gpu`](crate::Renderer::gpu)). Being unique in the process,
/// generations also tell apart the devices of different owners.
pub fn next_generation() -> u64 {
    NEXT_GENERATION.fetch_add(1, Ordering::Relaxed)
}

/// The message of a refused handle.
fn stale(what: &str, handle: u64, current: u64) -> String {
    format!(
        "{what} was made on device generation {handle}, not the current {current}: refused \
         (re-create it after device loss)"
    )
}

fn check(what: &str, handle: u64, current: u64) -> Result<(), String> {
    if handle == current {
        Ok(())
    } else {
        Err(stale(what, handle, current))
    }
}

/// Operations refused by a [`Recorder`] or [`Staging`]: the first message
/// and how many more.
#[derive(Debug, Default)]
pub(crate) struct Refusals {
    first: Option<String>,
    more: u32,
}

impl Refusals {
    fn refuse(&mut self, message: String) -> RenderError {
        self.note(message.clone());
        RenderError::Extension(message)
    }

    /// Keeps `message` for [`Refusals::take`], for a refusal returned as
    /// another error than [`RenderError::Extension`].
    fn note(&mut self, message: String) {
        if self.first.is_none() {
            self.first = Some(message);
        } else {
            self.more = self.more.saturating_add(1);
        }
    }

    fn take(&mut self) -> Option<RenderError> {
        let first = self.first.take()?;
        let more = std::mem::take(&mut self.more);
        Some(RenderError::Extension(if more == 0 {
            first
        } else {
            format!("{first} (and {more} more refused operations)")
        }))
    }
}

macro_rules! owned_handle {
    ($(#[$doc:meta])* $name:ident, $raw:ty) => {
        $(#[$doc])*
        ///
        /// An opaque handle: its fields are private and it has no safe
        /// accessor of the wgpu object it wraps. Cloning it is cheap.
        #[derive(Clone, Debug)]
        pub struct $name {
            pub(crate) raw: $raw,
            pub(crate) generation: u64,
        }

        impl $name {
            /// The generation of the device it was made on.
            pub fn generation(&self) -> u64 {
                self.generation
            }

            // trusted: begin
            /// The wrapped wgpu object.
            ///
            /// # Safety
            ///
            /// The object leads to its device and the device's queue. The
            /// caller keeps the contract of
            /// [`FrameContext::trusted`](crate::FrameContext::trusted): it
            /// only creates resources, encodes and stages with it (and what
            /// it reaches from it), never submits, presents, writes the
            /// queue, polls, waits or maps, and keeps no queue.
            #[allow(unsafe_code)]
            pub unsafe fn as_raw(&self) -> &$raw {
                &self.raw
            }
            // trusted: end
        }
    };
}

macro_rules! borrowed_handle {
    ($(#[$doc:meta])* $name:ident, $owned:ident, $raw:ty) => {
        $(#[$doc])*
        ///
        /// Opaque like the owned handles: private fields, no safe accessor
        /// of the wgpu object. Made from a `&`
        #[doc = concat!("[`", stringify!($owned), "`]")]
        /// (`From`), handed out by the engine, or wrapped by an owner
        /// (`new`).
        #[derive(Clone, Copy, Debug)]
        pub struct $name<'a> {
            pub(crate) raw: &'a $raw,
            pub(crate) generation: u64,
        }

        impl<'a> $name<'a> {
            // trusted: begin
            /// Wraps `raw`, an object of device generation `generation`.
            /// Only code that holds the object can call it, so it is safe;
            /// owners use it to hand their objects to restricted code.
            pub fn new(raw: &'a $raw, generation: u64) -> Self {
                Self { raw, generation }
            }
            // trusted: end

            /// The generation of the device the object was made on.
            pub fn generation(&self) -> u64 {
                self.generation
            }

            // trusted: begin
            /// The referenced wgpu object.
            ///
            /// # Safety
            ///
            /// As for the owned handles' `as_raw`: the contract of
            /// [`FrameContext::trusted`](crate::FrameContext::trusted).
            #[allow(unsafe_code)]
            pub unsafe fn as_raw(&self) -> &'a $raw {
                self.raw
            }
            // trusted: end
        }

        impl<'a> From<&'a $owned> for $name<'a> {
            fn from(handle: &'a $owned) -> Self {
                Self {
                    raw: &handle.raw,
                    generation: handle.generation,
                }
            }
        }
    };
}

owned_handle!(
    /// A GPU buffer made with [`Gpu::create_buffer`].
    Buffer,
    wgpu::Buffer
);
owned_handle!(
    /// A GPU texture made with [`Gpu::create_texture`].
    Texture,
    wgpu::Texture
);
owned_handle!(
    /// A view of a [`Texture`].
    TextureView,
    wgpu::TextureView
);
owned_handle!(
    /// A sampler made with [`Gpu::create_sampler`].
    Sampler,
    wgpu::Sampler
);
owned_handle!(
    /// A shader module made with [`Gpu::create_shader`] (validated WGSL).
    ShaderModule,
    wgpu::ShaderModule
);
owned_handle!(
    /// A bind group layout.
    BindGroupLayout,
    wgpu::BindGroupLayout
);
owned_handle!(
    /// A bind group made with [`Gpu::create_bind_group`].
    BindGroup,
    wgpu::BindGroup
);
owned_handle!(
    /// A render pipeline made with [`Gpu::create_render_pipeline`].
    RenderPipeline,
    wgpu::RenderPipeline
);
owned_handle!(
    /// A compute pipeline made with [`Gpu::create_compute_pipeline`].
    ComputePipeline,
    wgpu::ComputePipeline
);

borrowed_handle!(
    /// A borrowed buffer: a [`Buffer`] or an engine buffer
    /// ([`FrameContext::storage_buffer`](crate::FrameContext::storage_buffer)).
    BufferRef,
    Buffer,
    wgpu::Buffer
);
borrowed_handle!(
    /// A borrowed texture view: a [`TextureView`] or an engine view
    /// ([`FrameContext::output_view`](crate::FrameContext::output_view),
    /// [`FrameContext::scene_color`](crate::FrameContext::scene_color), …).
    TextureViewRef,
    TextureView,
    wgpu::TextureView
);
borrowed_handle!(
    /// A borrowed bind group: a [`BindGroup`] or the engine's
    /// ([`FrameContext::frame_globals`](crate::FrameContext::frame_globals)).
    BindGroupRef,
    BindGroup,
    wgpu::BindGroup
);
borrowed_handle!(
    /// A borrowed bind group layout: a [`BindGroupLayout`] or the engine's
    /// ([`FrameContext::frame_globals_layout`](crate::FrameContext::frame_globals_layout)).
    BindGroupLayoutRef,
    BindGroupLayout,
    wgpu::BindGroupLayout
);

impl Buffer {
    /// Size in bytes.
    pub fn size(&self) -> u64 {
        self.raw.size()
    }

    /// Usage flags.
    pub fn usage(&self) -> wgpu::BufferUsages {
        self.raw.usage()
    }
}

impl BufferRef<'_> {
    /// Size in bytes.
    pub fn size(&self) -> u64 {
        self.raw.size()
    }

    /// Usage flags.
    pub fn usage(&self) -> wgpu::BufferUsages {
        self.raw.usage()
    }
}

impl Texture {
    /// A view of the texture.
    pub fn create_view(&self, desc: &wgpu::TextureViewDescriptor<'_>) -> TextureView {
        TextureView {
            raw: self.raw.create_view(desc),
            generation: self.generation,
        }
    }

    /// Size of mip level 0.
    pub fn size(&self) -> wgpu::Extent3d {
        self.raw.size()
    }

    /// Texel format.
    pub fn format(&self) -> wgpu::TextureFormat {
        self.raw.format()
    }

    /// Usage flags.
    pub fn usage(&self) -> wgpu::TextureUsages {
        self.raw.usage()
    }

    /// Number of mip levels.
    pub fn mip_level_count(&self) -> u32 {
        self.raw.mip_level_count()
    }

    /// Samples per texel.
    pub fn sample_count(&self) -> u32 {
        self.raw.sample_count()
    }

    /// Dimension.
    pub fn dimension(&self) -> wgpu::TextureDimension {
        self.raw.dimension()
    }
}

impl RenderPipeline {
    /// The layout of bind group `index` (derived from the shader or
    /// explicit). An index past the pipeline's groups is a device error.
    pub fn bind_group_layout(&self, index: u32) -> BindGroupLayout {
        BindGroupLayout {
            raw: self.raw.get_bind_group_layout(index),
            generation: self.generation,
        }
    }
}

impl ComputePipeline {
    /// The layout of bind group `index` (derived from the shader or
    /// explicit). An index past the pipeline's groups is a device error.
    pub fn bind_group_layout(&self, index: u32) -> BindGroupLayout {
        BindGroupLayout {
            raw: self.raw.get_bind_group_layout(index),
            generation: self.generation,
        }
    }
}

/// One entry of [`Gpu::create_bind_group`].
#[derive(Clone, Copy, Debug)]
pub struct BindEntry<'a> {
    /// The binding number.
    pub binding: u32,
    /// What is bound.
    pub resource: BindResource<'a>,
}

impl<'a> BindEntry<'a> {
    /// The whole of `buffer` at `binding`.
    pub fn buffer(binding: u32, buffer: impl Into<BufferRef<'a>>) -> Self {
        Self {
            binding,
            resource: BindResource::Buffer {
                buffer: buffer.into(),
                offset: 0,
                size: None,
            },
        }
    }

    /// `view` at `binding`.
    pub fn texture_view(binding: u32, view: impl Into<TextureViewRef<'a>>) -> Self {
        Self {
            binding,
            resource: BindResource::TextureView(view.into()),
        }
    }

    /// `sampler` at `binding`.
    pub fn sampler(binding: u32, sampler: &'a Sampler) -> Self {
        Self {
            binding,
            resource: BindResource::Sampler(sampler),
        }
    }
}

/// A resource bound by a [`BindEntry`].
#[derive(Clone, Copy, Debug)]
pub enum BindResource<'a> {
    /// A range of a buffer.
    Buffer {
        /// The buffer.
        buffer: BufferRef<'a>,
        /// First byte.
        offset: u64,
        /// Bytes bound; `None` = to the end of the buffer.
        size: Option<NonZeroU64>,
    },
    /// A texture view.
    TextureView(TextureViewRef<'a>),
    /// A sampler.
    Sampler(&'a Sampler),
}

impl<'a> BindResource<'a> {
    fn check(&self, current: u64) -> Result<(), String> {
        match self {
            BindResource::Buffer { buffer, .. } => {
                check("a bound buffer", buffer.generation, current)
            }
            BindResource::TextureView(view) => {
                check("a bound texture view", view.generation, current)
            }
            BindResource::Sampler(sampler) => check("a bound sampler", sampler.generation, current),
        }
    }

    fn raw(&self) -> wgpu::BindingResource<'a> {
        match *self {
            BindResource::Buffer {
                buffer,
                offset,
                size,
            } => wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: buffer.raw,
                offset,
                size,
            }),
            BindResource::TextureView(view) => wgpu::BindingResource::TextureView(view.raw),
            BindResource::Sampler(sampler) => wgpu::BindingResource::Sampler(&sampler.raw),
        }
    }
}

/// Description of a render pipeline ([`Gpu::create_render_pipeline`]).
#[derive(Clone, Debug)]
pub struct RenderPipelineDesc<'a> {
    /// Debug label (also used in error messages).
    pub label: Option<&'a str>,
    /// Bind group layouts, group 0 first; `None` derives them from the
    /// shaders.
    pub layouts: Option<&'a [BindGroupLayoutRef<'a>]>,
    /// Vertex stage: module and entry point.
    pub vertex: (&'a ShaderModule, &'a str),
    /// Fragment stage: module and entry point.
    pub fragment: Option<(&'a ShaderModule, &'a str)>,
    /// Vertex buffer layouts by slot (`None` = an unused slot).
    pub vertex_buffers: &'a [Option<wgpu::VertexBufferLayout<'a>>],
    /// Colour targets (of the fragment stage).
    pub targets: &'a [Option<wgpu::ColorTargetState>],
    /// Primitive state.
    pub primitive: wgpu::PrimitiveState,
    /// Depth and stencil state.
    pub depth_stencil: Option<wgpu::DepthStencilState>,
    /// Multisample state.
    pub multisample: wgpu::MultisampleState,
}

/// Description of a compute pipeline ([`Gpu::create_compute_pipeline`]).
#[derive(Clone, Copy, Debug)]
pub struct ComputePipelineDesc<'a> {
    /// Debug label (also used in error messages).
    pub label: Option<&'a str>,
    /// Bind group layouts, group 0 first; `None` derives them from the
    /// shader.
    pub layouts: Option<&'a [BindGroupLayoutRef<'a>]>,
    /// The shader module.
    pub module: &'a ShaderModule,
    /// The entry point.
    pub entry_point: &'a str,
}

/// Description of a render pass ([`Recorder::render_pass`]).
#[derive(Clone, Copy, Debug, Default)]
pub struct RenderPassDesc<'a> {
    /// Debug label.
    pub label: Option<&'a str>,
    /// Colour attachments (at most [`MAX_COLOR_ATTACHMENTS`]).
    pub color: &'a [Option<ColorAttachment<'a>>],
    /// Depth/stencil attachment.
    pub depth_stencil: Option<DepthAttachment<'a>>,
}

/// A colour attachment of a [`RenderPassDesc`].
#[derive(Clone, Copy, Debug)]
pub struct ColorAttachment<'a> {
    /// The view rendered into.
    pub view: TextureViewRef<'a>,
    /// The view a multisampled `view` resolves into.
    pub resolve_target: Option<TextureViewRef<'a>>,
    /// Load and store operations.
    pub ops: wgpu::Operations<wgpu::Color>,
}

/// The depth/stencil attachment of a [`RenderPassDesc`].
#[derive(Clone, Copy, Debug)]
pub struct DepthAttachment<'a> {
    /// The depth/stencil view.
    pub view: TextureViewRef<'a>,
    /// Depth operations (`None` = read-only depth).
    pub depth_ops: Option<wgpu::Operations<f32>>,
    /// Stencil operations (`None` = read-only stencil).
    pub stencil_ops: Option<wgpu::Operations<u32>>,
}

/// Creates GPU resources on the engine's device.
///
/// Handed out per call (its lifetime is the call's), so restricted code
/// cannot keep the device. It has no queue and nothing that leads to one:
/// no command encoder, no polling, no error scopes, no raw shader modules.
#[derive(Clone, Copy, Debug)]
pub struct Gpu<'a> {
    pub(crate) device: &'a wgpu::Device,
    generation: u64,
}

impl<'a> Gpu<'a> {
    /// Wraps `device`, of device generation `generation` (see
    /// [`next_generation`]). Only code that holds the device can call it,
    /// so it is safe.
    pub fn new(device: &'a wgpu::Device, generation: u64) -> Self {
        Self { device, generation }
    }

    /// The device generation: handles made through this `Gpu` carry it,
    /// and it changes when the device does (compare it to know when to
    /// re-create resources after device loss).
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// The device's features.
    pub fn features(&self) -> wgpu::Features {
        self.device.features()
    }

    /// The device's limits.
    pub fn limits(&self) -> wgpu::Limits {
        self.device.limits()
    }

    fn check(&self, what: &str, generation: u64) -> Result<(), RenderError> {
        check(what, generation, self.generation).map_err(RenderError::Extension)
    }

    /// Validates `wgsl` on the CPU (naga), then creates the module. Invalid
    /// WGSL, or a module the device rejects, is an error.
    pub fn create_shader(&self, label: &str, wgsl: &str) -> Result<ShaderModule, ShaderError> {
        validate_wgsl(label, wgsl)?;
        let (raw, error) = scope::capture(self.device, || {
            self.device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some(label),
                    source: wgpu::ShaderSource::Wgsl(wgsl.into()),
                })
        });
        match error {
            None => Ok(ShaderModule {
                raw,
                generation: self.generation,
            }),
            Some(message) => Err(ShaderError::Device {
                name: label.to_owned(),
                message,
            }),
        }
    }

    /// Creates a buffer. `mapped_at_creation` is ignored (restricted code
    /// cannot map). Write it with [`Staging::stage_buffer`] (it needs
    /// [`wgpu::BufferUsages::COPY_DST`]). An invalid descriptor is a device
    /// error.
    pub fn create_buffer(&self, desc: &wgpu::BufferDescriptor<'_>) -> Buffer {
        Buffer {
            raw: self.device.create_buffer(&wgpu::BufferDescriptor {
                mapped_at_creation: false,
                ..desc.clone()
            }),
            generation: self.generation,
        }
    }

    /// Creates a texture. An invalid descriptor is a device error.
    pub fn create_texture(&self, desc: &wgpu::TextureDescriptor<'_>) -> Texture {
        Texture {
            raw: self.device.create_texture(desc),
            generation: self.generation,
        }
    }

    /// Creates a sampler. An invalid descriptor is a device error.
    pub fn create_sampler(&self, desc: &wgpu::SamplerDescriptor<'_>) -> Sampler {
        Sampler {
            raw: self.device.create_sampler(desc),
            generation: self.generation,
        }
    }

    /// Creates a bind group layout. Invalid entries are a device error.
    pub fn create_bind_group_layout(
        &self,
        label: Option<&str>,
        entries: &[wgpu::BindGroupLayoutEntry],
    ) -> BindGroupLayout {
        BindGroupLayout {
            raw: self
                .device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label, entries }),
            generation: self.generation,
        }
    }

    /// Creates a bind group of `layout`. A layout or resource of an earlier
    /// device is refused ([`RenderError::Extension`]); entries the device
    /// rejects are a [`RenderError::Validation`].
    pub fn create_bind_group<'l>(
        &self,
        label: Option<&str>,
        layout: impl Into<BindGroupLayoutRef<'l>>,
        entries: &[BindEntry<'_>],
    ) -> Result<BindGroup, RenderError> {
        let layout = layout.into();
        self.check("the bind group layout", layout.generation)?;
        for entry in entries {
            entry
                .resource
                .check(self.generation)
                .map_err(RenderError::Extension)?;
        }
        let raw_entries: Vec<wgpu::BindGroupEntry<'_>> = entries
            .iter()
            .map(|entry| wgpu::BindGroupEntry {
                binding: entry.binding,
                resource: entry.resource.raw(),
            })
            .collect();
        let (raw, error) = scope::capture(self.device, || {
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label,
                layout: layout.raw,
                entries: &raw_entries,
            })
        });
        match error {
            None => Ok(BindGroup {
                raw,
                generation: self.generation,
            }),
            Some(message) => Err(RenderError::Validation(message)),
        }
    }

    /// The pipeline layout of `layouts` (checked), if any.
    fn pipeline_layout(
        &self,
        label: Option<&str>,
        layouts: Option<&[BindGroupLayoutRef<'_>]>,
    ) -> Result<Option<wgpu::PipelineLayout>, RenderError> {
        let Some(layouts) = layouts else {
            return Ok(None);
        };
        for layout in layouts {
            self.check("a pipeline's bind group layout", layout.generation)?;
        }
        let groups: Vec<Option<&wgpu::BindGroupLayout>> =
            layouts.iter().map(|layout| Some(layout.raw)).collect();
        Ok(Some(self.device.create_pipeline_layout(
            &wgpu::PipelineLayoutDescriptor {
                label,
                bind_group_layouts: &groups,
                immediate_size: 0,
            },
        )))
    }

    /// Creates a render pipeline. Modules or layouts of an earlier device
    /// are refused ([`RenderError::Extension`]); a pipeline the device
    /// rejects is a [`ShaderError::Device`].
    pub fn create_render_pipeline(
        &self,
        desc: &RenderPipelineDesc<'_>,
    ) -> Result<RenderPipeline, RenderError> {
        self.check("the vertex shader module", desc.vertex.0.generation)?;
        if let Some((module, _)) = desc.fragment {
            self.check("the fragment shader module", module.generation)?;
        }
        let name = desc.label.unwrap_or("render pipeline");
        let ((raw, layout), error) = scope::capture(self.device, || {
            let layout = self.pipeline_layout(desc.label, desc.layouts);
            let raw = layout.as_ref().ok().map(|layout| {
                self.device
                    .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                        label: desc.label,
                        layout: layout.as_ref(),
                        vertex: wgpu::VertexState {
                            module: &desc.vertex.0.raw,
                            entry_point: Some(desc.vertex.1),
                            compilation_options: Default::default(),
                            buffers: desc.vertex_buffers,
                        },
                        primitive: desc.primitive,
                        depth_stencil: desc.depth_stencil.clone(),
                        multisample: desc.multisample,
                        fragment: desc.fragment.map(|(module, entry)| wgpu::FragmentState {
                            module: &module.raw,
                            entry_point: Some(entry),
                            compilation_options: Default::default(),
                            targets: desc.targets,
                        }),
                        multiview_mask: None,
                        cache: None,
                    })
            });
            (raw, layout)
        });
        layout?;
        match (raw, error) {
            (Some(raw), None) => Ok(RenderPipeline {
                raw,
                generation: self.generation,
            }),
            (_, message) => Err(RenderError::Shader(ShaderError::Device {
                name: name.to_owned(),
                message: message.unwrap_or_default(),
            })),
        }
    }

    /// Creates a compute pipeline. A module or layouts of an earlier device
    /// are refused ([`RenderError::Extension`]); a pipeline the device
    /// rejects is a [`ShaderError::Device`].
    pub fn create_compute_pipeline(
        &self,
        desc: &ComputePipelineDesc<'_>,
    ) -> Result<ComputePipeline, RenderError> {
        self.check("the compute shader module", desc.module.generation)?;
        let name = desc.label.unwrap_or("compute pipeline");
        let ((raw, layout), error) = scope::capture(self.device, || {
            let layout = self.pipeline_layout(desc.label, desc.layouts);
            let raw = layout.as_ref().ok().map(|layout| {
                self.device
                    .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: desc.label,
                        layout: layout.as_ref(),
                        module: &desc.module.raw,
                        entry_point: Some(desc.entry_point),
                        compilation_options: Default::default(),
                        cache: None,
                    })
            });
            (raw, layout)
        });
        layout?;
        match (raw, error) {
            (Some(raw), None) => Ok(ComputePipeline {
                raw,
                generation: self.generation,
            }),
            (_, message) => Err(RenderError::Shader(ShaderError::Device {
                name: name.to_owned(),
                message: message.unwrap_or_default(),
            })),
        }
    }

    // trusted: begin
    /// Wraps a buffer made with the raw device (trusted or owner code),
    /// stamped with this generation.
    pub fn adopt_buffer(&self, raw: wgpu::Buffer) -> Buffer {
        Buffer {
            raw,
            generation: self.generation,
        }
    }

    /// Wraps a texture view made with the raw device.
    pub fn adopt_texture_view(&self, raw: wgpu::TextureView) -> TextureView {
        TextureView {
            raw,
            generation: self.generation,
        }
    }

    /// Wraps a bind group made with the raw device.
    pub fn adopt_bind_group(&self, raw: wgpu::BindGroup) -> BindGroup {
        BindGroup {
            raw,
            generation: self.generation,
        }
    }

    /// Wraps a bind group layout made with the raw device.
    pub fn adopt_bind_group_layout(&self, raw: wgpu::BindGroupLayout) -> BindGroupLayout {
        BindGroupLayout {
            raw,
            generation: self.generation,
        }
    }
    // trusted: end
}

/// The start and end of `range` in a buffer of `size` bytes, if it is a
/// range inside it. An empty range is one (`start == end`, also at the end
/// of the buffer), as for wgpu, which binds an empty vertex or index range.
fn byte_range(range: impl RangeBounds<u64>, size: u64) -> Option<(u64, u64)> {
    let start = match range.start_bound() {
        Bound::Included(&s) => s,
        Bound::Excluded(&s) => s.checked_add(1)?,
        Bound::Unbounded => 0,
    };
    let end = match range.end_bound() {
        Bound::Included(&e) => e.checked_add(1)?,
        Bound::Excluded(&e) => e,
        Bound::Unbounded => size,
    };
    (start <= end && end <= size).then_some((start, end))
}

/// Why wgpu would reject copying `size` bytes from `source` at
/// `source_offset` to `destination` at `destination_offset`, if it would
/// (the checks of wgpu-core 31's `copy_buffer_to_buffer`, but the WebGL
/// downlevel rule on index buffers).
fn buffer_copy_refusal(
    source: BufferRef<'_>,
    source_offset: u64,
    destination: BufferRef<'_>,
    destination_offset: u64,
    size: u64,
) -> Option<String> {
    let align = wgpu::COPY_BUFFER_ALIGNMENT;
    if source.raw == destination.raw {
        return Some("a buffer copy whose source is its destination".to_owned());
    }
    if !source.raw.usage().contains(wgpu::BufferUsages::COPY_SRC) {
        return Some("a buffer copy from a buffer without COPY_SRC".to_owned());
    }
    if !destination
        .raw
        .usage()
        .contains(wgpu::BufferUsages::COPY_DST)
    {
        return Some("a buffer copy into a buffer without COPY_DST".to_owned());
    }
    if !(size.is_multiple_of(align)
        && source_offset.is_multiple_of(align)
        && destination_offset.is_multiple_of(align))
    {
        return Some(format!(
            "a buffer copy of {size} bytes from offset {source_offset} to offset \
             {destination_offset}: not a multiple of {align}"
        ));
    }
    let inside = |offset: u64, buffer: BufferRef<'_>| {
        offset
            .checked_add(size)
            .is_some_and(|end| end <= buffer.raw.size())
    };
    if !inside(source_offset, source) || !inside(destination_offset, destination) {
        return Some(format!(
            "a buffer copy of {size} bytes from offset {source_offset} of {} bytes to offset \
             {destination_offset} of {} bytes: out of bounds",
            source.raw.size(),
            destination.raw.size()
        ));
    }
    None
}

/// Why wgpu would reject clearing `size` bytes (`None`: to the end) of
/// `buffer` from `offset`, if it would (wgpu-core 31's `clear_buffer`).
fn buffer_clear_refusal(buffer: BufferRef<'_>, offset: u64, size: Option<u64>) -> Option<String> {
    let align = wgpu::COPY_BUFFER_ALIGNMENT;
    if !buffer.raw.usage().contains(wgpu::BufferUsages::COPY_DST) {
        return Some("a cleared buffer without COPY_DST".to_owned());
    }
    let whole = buffer.raw.size();
    let size = size.unwrap_or(whole.saturating_sub(offset));
    if !offset.is_multiple_of(align) || !size.is_multiple_of(align) {
        return Some(format!(
            "a clear of {size} bytes at offset {offset}: not a multiple of {align}"
        ));
    }
    if offset.checked_add(size).is_none_or(|end| end > whole) {
        return Some(format!(
            "a clear of {size} bytes at offset {offset} of a buffer of {whole} bytes: out of \
             bounds"
        ));
    }
    None
}

/// Records commands into an encoder the engine owns (the frame's, or a
/// stage's). It never finishes or submits it: the host does, inside its
/// frame.
///
/// A handle of an earlier device, or an operation wgpu would reject that the
/// method checks (see each one), is refused: the operation records nothing
/// (an open pass stops recording; see [`RenderPass`]) and a
/// [`RenderError::Extension`] is kept for [`Recorder::take_error`]. In a
/// frame hook, the renderer reports what the hook did not take with
/// [`Renderer::take_errors`](crate::Renderer::take_errors) and the frame is
/// still produced.
pub struct Recorder<'a> {
    encoder: &'a mut wgpu::CommandEncoder,
    generation: u64,
    refusals: Refusals,
}

impl std::fmt::Debug for Recorder<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Recorder")
            .field("generation", &self.generation)
            .field("refusals", &self.refusals)
            .finish_non_exhaustive()
    }
}

impl<'a> Recorder<'a> {
    /// Wraps `encoder`, of a device of generation `generation`. Only code
    /// that holds an encoder can call it, so it is safe.
    pub fn new(encoder: &'a mut wgpu::CommandEncoder, generation: u64) -> Self {
        Self {
            encoder,
            generation,
            refusals: Refusals::default(),
        }
    }

    /// The device generation of the encoder.
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// The first refused operation since the last call (and how many more
    /// there were), if any.
    pub fn take_error(&mut self) -> Option<RenderError> {
        self.refusals.take()
    }

    /// The raw encoder, for the crate's own helpers and the trusted path.
    pub(crate) fn encoder_mut(&mut self) -> &mut wgpu::CommandEncoder {
        self.encoder
    }

    /// Refuses an operation: records `message` and returns its error.
    pub(crate) fn refuse(&mut self, message: String) -> RenderError {
        self.refusals.refuse(message)
    }

    /// Checks a handle's generation, refusing it if it is stale.
    pub(crate) fn admit(&mut self, what: &str, generation: u64) -> Result<(), RenderError> {
        check(what, generation, self.generation).map_err(|message| self.refuse(message))
    }

    /// Begins a render pass. An attachment of an earlier device (or more
    /// than [`MAX_COLOR_ATTACHMENTS`]) is refused and the returned pass
    /// records nothing.
    pub fn render_pass(&mut self, desc: &RenderPassDesc<'_>) -> RenderPass<'_> {
        let generation = self.generation;
        let checked = (|| {
            if desc.color.len() > MAX_COLOR_ATTACHMENTS {
                return Err(format!(
                    "a render pass of {} colour attachments (at most {MAX_COLOR_ATTACHMENTS})",
                    desc.color.len()
                ));
            }
            for attachment in desc.color.iter().flatten() {
                check(
                    "a colour attachment",
                    attachment.view.generation,
                    generation,
                )?;
                if let Some(resolve) = attachment.resolve_target {
                    check("a resolve target", resolve.generation, generation)?;
                }
            }
            if let Some(depth) = &desc.depth_stencil {
                check("a depth attachment", depth.view.generation, generation)?;
            }
            Ok(())
        })();
        if let Err(message) = checked {
            self.refusals.refuse(message);
            return RenderPass {
                pass: None,
                generation,
                refusals: &mut self.refusals,
            };
        }
        let mut colors: [Option<wgpu::RenderPassColorAttachment<'_>>; MAX_COLOR_ATTACHMENTS] =
            Default::default();
        for (slot, attachment) in colors.iter_mut().zip(desc.color) {
            *slot = attachment.map(|a| wgpu::RenderPassColorAttachment {
                view: a.view.raw,
                depth_slice: None,
                resolve_target: a.resolve_target.map(|r| r.raw),
                ops: a.ops,
            });
        }
        let pass = self.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: desc.label,
            color_attachments: &colors[..desc.color.len()],
            depth_stencil_attachment: desc.depth_stencil.map(|d| {
                wgpu::RenderPassDepthStencilAttachment {
                    view: d.view.raw,
                    depth_ops: d.depth_ops,
                    stencil_ops: d.stencil_ops,
                }
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        RenderPass {
            pass: Some(pass),
            generation,
            refusals: &mut self.refusals,
        }
    }

    /// Begins a compute pass.
    pub fn compute_pass(&mut self, label: Option<&str>) -> ComputePass<'_> {
        let pass = self
            .encoder
            .begin_compute_pass(&wgpu::ComputePassDescriptor {
                label,
                timestamp_writes: None,
            });
        ComputePass {
            pass: Some(pass),
            generation: self.generation,
            refusals: &mut self.refusals,
        }
    }

    /// Copies `size` bytes from `source` at `source_offset` to
    /// `destination` at `destination_offset`.
    ///
    /// Refused, recording nothing, as wgpu would reject it: a buffer of an
    /// earlier device, the same buffer on both sides, a source without
    /// `COPY_SRC` or a destination without `COPY_DST`, offsets or a size
    /// that are not multiples of 4, or a range past either end. (Not
    /// checked: the WebGL downlevel rule on copies involving index
    /// buffers, which the backends this engine targets do not have.)
    pub fn copy_buffer_to_buffer<'s, 'd>(
        &mut self,
        source: impl Into<BufferRef<'s>>,
        source_offset: u64,
        destination: impl Into<BufferRef<'d>>,
        destination_offset: u64,
        size: u64,
    ) {
        let (source, destination) = (source.into(), destination.into());
        if self.admit("a copy source", source.generation).is_err()
            || self
                .admit("a copy destination", destination.generation)
                .is_err()
        {
            return;
        }
        if let Some(message) =
            buffer_copy_refusal(source, source_offset, destination, destination_offset, size)
        {
            self.refuse(message);
            return;
        }
        self.encoder.copy_buffer_to_buffer(
            source.raw,
            source_offset,
            destination.raw,
            destination_offset,
            size,
        );
    }

    /// Fills `size` bytes of `buffer` from `offset` with zeros (`None` = to
    /// the end).
    ///
    /// Refused, recording nothing, as wgpu would reject it: a buffer of an
    /// earlier device or without `COPY_DST`, an offset or size that is not
    /// a multiple of 4, or a range past the end.
    pub fn clear_buffer<'b>(
        &mut self,
        buffer: impl Into<BufferRef<'b>>,
        offset: u64,
        size: Option<u64>,
    ) {
        let buffer = buffer.into();
        if self.admit("a cleared buffer", buffer.generation).is_err() {
            return;
        }
        match buffer_clear_refusal(buffer, offset, size) {
            Some(message) => {
                self.refuse(message);
            }
            None => self.encoder.clear_buffer(buffer.raw, offset, size),
        }
    }

    /// Opens a debug group.
    pub fn push_debug_group(&mut self, label: &str) {
        self.encoder.push_debug_group(label);
    }

    /// Closes the innermost debug group.
    pub fn pop_debug_group(&mut self) {
        self.encoder.pop_debug_group();
    }

    /// Inserts a debug marker.
    pub fn insert_debug_marker(&mut self, label: &str) {
        self.encoder.insert_debug_marker(label);
    }
}

/// A render pass of a [`Recorder`]; it ends when dropped.
///
/// A refused operation (a handle of an earlier device, a buffer range out
/// of bounds, a vertex or index buffer without its usage or misaligned)
/// ends the pass: it and everything after it record nothing, so the pass
/// never reaches wgpu half-bound.
pub struct RenderPass<'p> {
    pass: Option<wgpu::RenderPass<'p>>,
    generation: u64,
    refusals: &'p mut Refusals,
}

impl std::fmt::Debug for RenderPass<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RenderPass")
            .field("recording", &self.pass.is_some())
            .field("generation", &self.generation)
            .finish_non_exhaustive()
    }
}

impl<'p> RenderPass<'p> {
    /// Whether the pass still records (no operation was refused).
    pub fn is_recording(&self) -> bool {
        self.pass.is_some()
    }

    /// The pass, if `generation` is current; otherwise ends it.
    fn admit(&mut self, what: &str, generation: u64) -> Option<&mut wgpu::RenderPass<'p>> {
        self.pass.as_ref()?;
        if let Err(message) = check(what, generation, self.generation) {
            self.refusals.refuse(message);
            self.pass = None;
        }
        self.pass.as_mut()
    }

    fn end_with(&mut self, message: String) {
        if self.pass.take().is_some() {
            self.refusals.refuse(message);
        }
    }

    /// Sets the pipeline.
    pub fn set_pipeline(&mut self, pipeline: &RenderPipeline) {
        if let Some(pass) = self.admit("a render pipeline", pipeline.generation) {
            pass.set_pipeline(&pipeline.raw);
        }
    }

    /// Binds `group` at `index` (with dynamic `offsets`).
    pub fn set_bind_group<'b>(
        &mut self,
        index: u32,
        group: impl Into<BindGroupRef<'b>>,
        offsets: &[u32],
    ) {
        let group = group.into();
        if let Some(pass) = self.admit("a bind group", group.generation) {
            pass.set_bind_group(index, Some(group.raw), offsets);
        }
    }

    /// Binds `range` of `buffer` as vertex buffer `slot`. An empty range is
    /// legal, as in wgpu. A buffer without `VERTEX`, a start that is not a
    /// multiple of 4 or a range past the end is refused (ends the pass).
    /// (Not checked: `slot` against the device's `max_vertex_buffers`.)
    pub fn set_vertex_buffer<'b>(
        &mut self,
        slot: u32,
        buffer: impl Into<BufferRef<'b>>,
        range: impl RangeBounds<u64>,
    ) {
        let buffer = buffer.into();
        let Some((start, end)) = byte_range(range, buffer.raw.size()) else {
            return self.end_with("a vertex buffer range out of bounds".to_owned());
        };
        if !buffer.raw.usage().contains(wgpu::BufferUsages::VERTEX) {
            return self.end_with("a vertex buffer without VERTEX".to_owned());
        }
        if !start.is_multiple_of(wgpu::VERTEX_ALIGNMENT) {
            return self.end_with(format!(
                "a vertex buffer range starting at {start}: not a multiple of {}",
                wgpu::VERTEX_ALIGNMENT
            ));
        }
        if let Some(pass) = self.admit("a vertex buffer", buffer.generation) {
            pass.set_vertex_buffer(slot, buffer.raw.slice(start..end));
        }
    }

    /// Binds `range` of `buffer` as the index buffer. An empty range is
    /// legal, as in wgpu. A buffer without `INDEX`, a start that is not a
    /// multiple of the index size or a range past the end is refused (ends
    /// the pass).
    pub fn set_index_buffer<'b>(
        &mut self,
        buffer: impl Into<BufferRef<'b>>,
        format: wgpu::IndexFormat,
        range: impl RangeBounds<u64>,
    ) {
        let buffer = buffer.into();
        let Some((start, end)) = byte_range(range, buffer.raw.size()) else {
            return self.end_with("an index buffer range out of bounds".to_owned());
        };
        if !buffer.raw.usage().contains(wgpu::BufferUsages::INDEX) {
            return self.end_with("an index buffer without INDEX".to_owned());
        }
        if !start.is_multiple_of(u64::from(format.byte_size())) {
            return self.end_with(format!(
                "an index buffer range starting at {start}: not a multiple of {}",
                format.byte_size()
            ));
        }
        if let Some(pass) = self.admit("an index buffer", buffer.generation) {
            pass.set_index_buffer(buffer.raw.slice(start..end), format);
        }
    }

    /// Sets the viewport.
    pub fn set_viewport(&mut self, x: f32, y: f32, w: f32, h: f32, min_depth: f32, max_depth: f32) {
        if let Some(pass) = &mut self.pass {
            pass.set_viewport(x, y, w, h, min_depth, max_depth);
        }
    }

    /// Sets the scissor rectangle.
    pub fn set_scissor_rect(&mut self, x: u32, y: u32, width: u32, height: u32) {
        if let Some(pass) = &mut self.pass {
            pass.set_scissor_rect(x, y, width, height);
        }
    }

    /// Sets the blend constant.
    pub fn set_blend_constant(&mut self, color: wgpu::Color) {
        if let Some(pass) = &mut self.pass {
            pass.set_blend_constant(color);
        }
    }

    /// Sets the stencil reference.
    pub fn set_stencil_reference(&mut self, reference: u32) {
        if let Some(pass) = &mut self.pass {
            pass.set_stencil_reference(reference);
        }
    }

    /// Draws `vertices` of `instances`.
    pub fn draw(&mut self, vertices: Range<u32>, instances: Range<u32>) {
        if let Some(pass) = &mut self.pass {
            pass.draw(vertices, instances);
        }
    }

    /// Draws `indices` (offset by `base_vertex`) of `instances`.
    pub fn draw_indexed(&mut self, indices: Range<u32>, base_vertex: i32, instances: Range<u32>) {
        if let Some(pass) = &mut self.pass {
            pass.draw_indexed(indices, base_vertex, instances);
        }
    }
}

/// A compute pass of a [`Recorder`]; it ends when dropped. A refused
/// operation ends it, as for [`RenderPass`].
pub struct ComputePass<'p> {
    pass: Option<wgpu::ComputePass<'p>>,
    generation: u64,
    refusals: &'p mut Refusals,
}

impl std::fmt::Debug for ComputePass<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ComputePass")
            .field("recording", &self.pass.is_some())
            .field("generation", &self.generation)
            .finish_non_exhaustive()
    }
}

impl<'p> ComputePass<'p> {
    /// Whether the pass still records (no operation was refused).
    pub fn is_recording(&self) -> bool {
        self.pass.is_some()
    }

    fn admit(&mut self, what: &str, generation: u64) -> Option<&mut wgpu::ComputePass<'p>> {
        self.pass.as_ref()?;
        if let Err(message) = check(what, generation, self.generation) {
            self.refusals.refuse(message);
            self.pass = None;
        }
        self.pass.as_mut()
    }

    /// Sets the pipeline.
    pub fn set_pipeline(&mut self, pipeline: &ComputePipeline) {
        if let Some(pass) = self.admit("a compute pipeline", pipeline.generation) {
            pass.set_pipeline(&pipeline.raw);
        }
    }

    /// Binds `group` at `index` (with dynamic `offsets`).
    pub fn set_bind_group<'b>(
        &mut self,
        index: u32,
        group: impl Into<BindGroupRef<'b>>,
        offsets: &[u32],
    ) {
        let group = group.into();
        if let Some(pass) = self.admit("a bind group", group.generation) {
            pass.set_bind_group(index, Some(group.raw), offsets);
        }
    }

    /// Dispatches `x` × `y` × `z` workgroups.
    pub fn dispatch_workgroups(&mut self, x: u32, y: u32, z: u32) {
        if let Some(pass) = &mut self.pass {
            pass.dispatch_workgroups(x, y, z);
        }
    }

    /// The raw pass, for the crate's own helpers.
    pub(crate) fn raw_mut(&mut self) -> Option<&mut wgpu::ComputePass<'p>> {
        self.pass.as_mut()
    }
}

/// Stages buffer and texture writes through the engine's upload path: the
/// host performs them before the frame's command buffers run.
///
/// It can only add writes: it cannot flush, discard, defer or take what the
/// engine staged. A handle of an earlier device, or a write the queue would
/// reject (out of bounds, no `COPY_DST`, unaligned, a compressed texture
/// region off its blocks; see each method), is refused: nothing is staged
/// and the error is returned and kept for [`Staging::take_error`].
pub struct Staging<'a> {
    pub(crate) uploads: &'a mut UploadQueue,
    generation: u64,
    refusals: Refusals,
}

impl std::fmt::Debug for Staging<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Staging")
            .field("generation", &self.generation)
            .field("pending_bytes", &self.uploads.pending_bytes())
            .finish_non_exhaustive()
    }
}

impl<'a> Staging<'a> {
    pub(crate) fn new(uploads: &'a mut UploadQueue, generation: u64) -> Self {
        Self {
            uploads,
            generation,
            refusals: Refusals::default(),
        }
    }

    /// The device generation writes are staged for.
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// The first refused write since the last call (and how many more
    /// there were), if any.
    pub fn take_error(&mut self) -> Option<RenderError> {
        self.refusals.take()
    }

    fn refuse(&mut self, message: String) -> RenderError {
        self.refusals.refuse(message)
    }

    /// Stages a copy of `data` for `buffer` at `offset`. Offset and length
    /// must be multiples of 4 ([`RenderError::Unaligned`]); the buffer
    /// needs [`wgpu::BufferUsages::COPY_DST`] and room for the write.
    pub fn stage_buffer<'b>(
        &mut self,
        buffer: impl Into<BufferRef<'b>>,
        offset: u64,
        data: &[u8],
    ) -> Result<(), RenderError> {
        let buffer = buffer.into();
        if let Err(message) = check("a staged buffer", buffer.generation, self.generation) {
            return Err(self.refuse(message));
        }
        if !buffer.raw.usage().contains(wgpu::BufferUsages::COPY_DST) {
            return Err(self.refuse("a staged buffer without COPY_DST".to_owned()));
        }
        let len = data.len() as u64;
        if offset
            .checked_add(len)
            .is_none_or(|end| end > buffer.raw.size())
        {
            return Err(self.refuse(format!(
                "a staged write of {len} bytes at offset {offset} into a buffer of {} bytes",
                buffer.raw.size()
            )));
        }
        let align = wgpu::COPY_BUFFER_ALIGNMENT;
        if !offset.is_multiple_of(align) || !len.is_multiple_of(align) {
            // Returned as `Unaligned`, as the queue's own check says, and
            // kept like every other refusal.
            self.refusals.note(format!(
                "a staged write of {len} bytes at offset {offset}: not a multiple of {align}"
            ));
            return Err(RenderError::Unaligned { offset, len });
        }
        self.uploads.stage_buffer(buffer.raw, offset, data)
    }

    /// Stages a copy of texel rows for `region` of `texture` (a 2D colour
    /// texture with [`wgpu::TextureUsages::COPY_DST`]). `bytes_per_row` is
    /// the row pitch of `data`, in bytes of rows of blocks for a compressed
    /// format.
    ///
    /// Refused as the queue would refuse it: a region that is empty, outside
    /// the mip (whose size counts in whole blocks), or whose origin or size
    /// is not a multiple of the format's block size (4x4 texels for BC, ETC2
    /// and most ASTC formats); `bytes_per_row` shorter than a row of the
    /// region; or `data` shorter than the region needs.
    pub fn stage_texture(
        &mut self,
        texture: &Texture,
        region: TextureRegion,
        bytes_per_row: u32,
        data: &[u8],
    ) -> Result<(), RenderError> {
        if let Err(message) = check("a staged texture", texture.generation, self.generation) {
            return Err(self.refuse(message));
        }
        if let Err(message) = texture_write_fits(&texture.raw, region, bytes_per_row, data.len()) {
            return Err(self.refuse(message));
        }
        self.uploads
            .stage_texture(&texture.raw, region, bytes_per_row, data);
        Ok(())
    }
}

/// What [`texture_write_check`] needs of a texture: plain data, so that the
/// rules can be tested without a device (or a device feature such as
/// compressed formats).
#[derive(Clone, Copy, Debug)]
struct TextureFacts {
    format: wgpu::TextureFormat,
    usage: wgpu::TextureUsages,
    sample_count: u32,
    dimension: wgpu::TextureDimension,
    size: wgpu::Extent3d,
    mip_level_count: u32,
}

impl TextureFacts {
    fn of(texture: &wgpu::Texture) -> Self {
        Self {
            format: texture.format(),
            usage: texture.usage(),
            sample_count: texture.sample_count(),
            dimension: texture.dimension(),
            size: texture.size(),
            mip_level_count: texture.mip_level_count(),
        }
    }
}

/// Whether the queue would accept a write of `len` bytes with
/// `bytes_per_row` into `region` of `texture`.
fn texture_write_fits(
    texture: &wgpu::Texture,
    region: TextureRegion,
    bytes_per_row: u32,
    len: usize,
) -> Result<(), String> {
    texture_write_check(TextureFacts::of(texture), region, bytes_per_row, len)
}

/// Whether wgpu-core 31's `Queue::write_texture` accepts the write that
/// [`UploadQueue::flush`] makes of `region` (origin `z` 0, one layer, aspect
/// `All`, offset 0, `bytes_per_row` given, `rows_per_image` the region's
/// height) with `len` bytes of data: its `validate_texture_copy_range`,
/// `validate_texture_copy_dst_format`, `validate_texture_buffer_copy` and
/// `validate_linear_texture_data`. Stricter in two places: only 2D colour
/// textures, and an empty region is refused rather than ignored.
fn texture_write_check(
    texture: TextureFacts,
    region: TextureRegion,
    bytes_per_row: u32,
    len: usize,
) -> Result<(), String> {
    let format = texture.format;
    if !texture.usage.contains(wgpu::TextureUsages::COPY_DST)
        || texture.sample_count != 1
        || texture.dimension != wgpu::TextureDimension::D2
        || format.is_depth_stencil_format()
    {
        return Err(
            "a staged texture that is not a single-sampled 2D colour texture with COPY_DST"
                .to_owned(),
        );
    }
    // `None` also for multi-planar formats, whose aspect `All` is not one
    // plane.
    let Some(block_size) = format.block_copy_size(None) else {
        return Err(format!("a staged texture of format {format:?}"));
    };
    let (block_width, block_height) = format.block_dimensions();
    let size = texture.size;
    let fits = region.mip_level < texture.mip_level_count && {
        // The mip's physical size: rounded up to whole blocks, so the last
        // partial block of a small mip of a compressed texture is writable.
        let width = (size.width >> region.mip_level)
            .max(1)
            .div_ceil(block_width)
            * block_width;
        let height = (size.height >> region.mip_level)
            .max(1)
            .div_ceil(block_height)
            * block_height;
        region.width > 0
            && region.height > 0
            && region
                .x
                .checked_add(region.width)
                .is_some_and(|end| end <= width)
            && region
                .y
                .checked_add(region.height)
                .is_some_and(|end| end <= height)
    };
    if !fits {
        return Err(format!(
            "a staged texture region {region:?} outside the texture ({}x{}, {} mips)",
            size.width, size.height, texture.mip_level_count
        ));
    }
    if !(region.x.is_multiple_of(block_width)
        && region.y.is_multiple_of(block_height)
        && region.width.is_multiple_of(block_width)
        && region.height.is_multiple_of(block_height))
    {
        return Err(format!(
            "a staged texture region {region:?} not aligned to the {block_width}x{block_height} \
             blocks of {format:?}"
        ));
    }
    let row = u64::from(region.width / block_width) * u64::from(block_size);
    let rows = u64::from(region.height / block_height);
    let needed = u64::from(bytes_per_row) * (rows - 1) + row;
    if u64::from(bytes_per_row) < row || (len as u64) < needed {
        return Err(format!(
            "a staged texture write of {len} bytes with {bytes_per_row} bytes per row for \
             {region:?} (rows of {row} bytes, {needed} bytes needed)"
        ));
    }
    Ok(())
}

impl UploadQueue {
    /// A [`Staging`] of this queue, for restricted code that should only
    /// add writes (generation `generation`: see [`next_generation`]). Safe:
    /// only the queue's owner can call it.
    pub fn staging(&mut self, generation: u64) -> Staging<'_> {
        Staging::new(self, generation)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generations_are_unique_and_never_zero() {
        let a = next_generation();
        let b = next_generation();
        assert!(a != 0 && b != 0 && a != b);
    }

    #[test]
    fn byte_ranges_must_be_inside_and_may_be_empty() {
        assert_eq!(byte_range(.., 16), Some((0, 16)));
        assert_eq!(byte_range(4..8, 16), Some((4, 8)));
        assert_eq!(byte_range(4..=7, 16), Some((4, 8)));
        assert_eq!(byte_range(8.., 16), Some((8, 16)));
        // Empty ranges are legal in wgpu (an empty mesh's vertex buffer).
        assert_eq!(byte_range(8..8, 16), Some((8, 8)));
        assert_eq!(byte_range(16.., 16), Some((16, 16)));
        assert_eq!(byte_range(.., 0), Some((0, 0)));
        assert_eq!(byte_range(..17, 16), None);
        assert_eq!(byte_range(17.., 16), None);
        #[allow(clippy::reversed_empty_ranges)]
        let reversed = 9..8;
        assert_eq!(byte_range(reversed, 16), None);
        assert_eq!(byte_range(..=u64::MAX, 16), None);
    }

    fn facts(format: wgpu::TextureFormat, width: u32, height: u32, mips: u32) -> TextureFacts {
        TextureFacts {
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: mips,
        }
    }

    fn region(mip_level: u32, x: u32, y: u32, width: u32, height: u32) -> TextureRegion {
        TextureRegion {
            mip_level,
            x,
            y,
            width,
            height,
        }
    }

    /// wgpu-core rejects a compressed write whose origin or size is not a
    /// multiple of the block (`UnalignedCopyOriginX/Y`, `UnalignedCopyWidth/
    /// Height`): a device error, fatal to a host. Each is refused here.
    #[test]
    fn compressed_writes_must_be_block_aligned() {
        for format in [
            wgpu::TextureFormat::Bc1RgbaUnorm,
            wgpu::TextureFormat::Etc2Rgb8Unorm,
            wgpu::TextureFormat::Astc {
                block: wgpu::AstcBlock::B4x4,
                channel: wgpu::AstcChannel::Unorm,
            },
        ] {
            let texture = facts(format, 16, 16, 1);
            let block = u64::from(format.block_copy_size(None).expect("copyable"));
            let fits = |r: TextureRegion| {
                let blocks = u64::from(r.width.div_ceil(4)) * u64::from(r.height.div_ceil(4));
                let row = (u64::from(r.width.div_ceil(4)) * block) as u32;
                texture_write_check(texture, r, row, (blocks * block) as usize)
            };
            assert_eq!(fits(region(0, 0, 0, 8, 8)), Ok(()), "{format:?}");
            assert_eq!(fits(region(0, 4, 8, 12, 4)), Ok(()), "{format:?}");
            for unaligned in [
                region(0, 0, 0, 6, 8),
                region(0, 0, 0, 8, 6),
                region(0, 2, 0, 8, 8),
                region(0, 0, 2, 8, 8),
                region(0, 0, 0, 1, 1),
            ] {
                let refused = fits(unaligned).expect_err("unaligned");
                assert!(
                    refused.contains("aligned"),
                    "{format:?} {unaligned:?}: {refused}"
                );
            }
        }
    }

    /// A small mip of a compressed texture is smaller than a block: wgpu
    /// measures it in whole blocks, so one block covers it.
    #[test]
    fn a_small_mip_is_written_in_whole_blocks() {
        let bc1 = wgpu::TextureFormat::Bc1RgbaUnorm;
        // 8x8 has mips 8, 4, 2 (physically 4) and 1 (physically 4).
        let texture = facts(bc1, 8, 8, 4);
        for mip in 1..4 {
            assert_eq!(
                texture_write_check(texture, region(mip, 0, 0, 4, 4), 8, 8),
                Ok(()),
                "mip {mip}"
            );
            assert!(texture_write_check(texture, region(mip, 0, 0, 8, 4), 16, 16).is_err());
        }
        assert!(texture_write_check(texture, region(4, 0, 0, 4, 4), 8, 8).is_err());
    }

    #[test]
    fn rows_and_data_must_cover_the_region() {
        let rgba = facts(wgpu::TextureFormat::Rgba8Unorm, 4, 4, 1);
        assert_eq!(
            texture_write_check(rgba, region(0, 0, 0, 4, 4), 16, 64),
            Ok(())
        );
        // A pitch longer than a row: the last row needs only its own bytes.
        assert_eq!(
            texture_write_check(rgba, region(0, 0, 0, 4, 4), 20, 76),
            Ok(())
        );
        assert!(texture_write_check(rgba, region(0, 0, 0, 4, 4), 20, 75).is_err());
        assert!(texture_write_check(rgba, region(0, 0, 0, 4, 4), 12, 64).is_err());
        assert!(texture_write_check(rgba, region(0, 0, 0, 4, 4), 16, 63).is_err());
        assert!(texture_write_check(rgba, region(0, 1, 0, 4, 4), 16, 64).is_err());
        assert!(texture_write_check(rgba, region(0, 0, 0, 0, 4), 16, 64).is_err());
        let bc1 = facts(wgpu::TextureFormat::Bc1RgbaUnorm, 16, 16, 1);
        // Rows of blocks: 8x8 texels are 2 rows of 2 blocks of 8 bytes.
        assert_eq!(
            texture_write_check(bc1, region(0, 0, 0, 8, 8), 16, 32),
            Ok(())
        );
        assert!(texture_write_check(bc1, region(0, 0, 0, 8, 8), 15, 32).is_err());
        assert!(texture_write_check(bc1, region(0, 0, 0, 8, 8), 16, 31).is_err());
    }

    #[test]
    fn only_single_sampled_2d_colour_textures_with_copy_dst_are_written() {
        let rgba = facts(wgpu::TextureFormat::Rgba8Unorm, 4, 4, 1);
        let ok = |t: TextureFacts| texture_write_check(t, region(0, 0, 0, 4, 4), 16, 64);
        assert_eq!(ok(rgba), Ok(()));
        assert!(ok(TextureFacts {
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            ..rgba
        })
        .is_err());
        assert!(ok(TextureFacts {
            sample_count: 4,
            ..rgba
        })
        .is_err());
        assert!(ok(TextureFacts {
            dimension: wgpu::TextureDimension::D3,
            ..rgba
        })
        .is_err());
        assert!(ok(TextureFacts {
            format: wgpu::TextureFormat::Depth32Float,
            ..rgba
        })
        .is_err());
        assert!(ok(TextureFacts {
            format: wgpu::TextureFormat::NV12,
            ..rgba
        })
        .is_err());
    }

    #[test]
    fn refusals_keep_the_first_message_and_count_the_rest() {
        let mut refusals = Refusals::default();
        assert!(refusals.take().is_none());
        let error = refusals.refuse(stale("a buffer", 1, 2));
        assert!(matches!(&error, RenderError::Extension(m) if m.contains("generation 1")));
        refusals.refuse("second".to_owned());
        refusals.refuse("third".to_owned());
        let taken = refusals.take().expect("refused");
        assert!(
            matches!(&taken, RenderError::Extension(m) if m.contains("a buffer") && m.contains("2 more")),
            "{taken:?}"
        );
        assert!(refusals.take().is_none());
    }
}
