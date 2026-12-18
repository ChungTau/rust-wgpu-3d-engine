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

use std::sync::atomic::{AtomicU64, Ordering};

use crate::error::RenderError;
#[cfg(doc)]
use crate::upload::UploadQueue;

mod descriptors;
mod handles;
mod recorder;
mod resource;
mod staging;
mod validation;

pub use descriptors::{
    BindEntry, BindResource, ColorAttachment, ComputePipelineDesc, DepthAttachment, RenderPassDesc,
    RenderPipelineDesc,
};
pub use handles::{
    BindGroup, BindGroupLayout, BindGroupLayoutRef, BindGroupRef, Buffer, BufferRef,
    ComputePipeline, RenderPipeline, Sampler, ShaderModule, Texture, TextureView, TextureViewRef,
};
pub use recorder::{ComputePass, Recorder, RenderPass};
pub use resource::Gpu;
pub use staging::Staging;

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
struct Refusals {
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
