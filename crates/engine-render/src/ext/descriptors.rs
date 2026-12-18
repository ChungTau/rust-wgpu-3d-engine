use std::num::NonZeroU64;

use super::{BindGroupLayoutRef, BufferRef, Sampler, ShaderModule, TextureViewRef};

/// One entry of [`Gpu::create_bind_group`](crate::ext::Gpu::create_bind_group).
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

/// Description of a render pipeline ([`Gpu::create_render_pipeline`](crate::ext::Gpu::create_render_pipeline)).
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

/// Description of a compute pipeline ([`Gpu::create_compute_pipeline`](crate::ext::Gpu::create_compute_pipeline)).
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

/// Description of a render pass ([`Recorder::render_pass`](crate::ext::Recorder::render_pass)).
#[derive(Clone, Copy, Debug, Default)]
pub struct RenderPassDesc<'a> {
    /// Debug label.
    pub label: Option<&'a str>,
    /// Colour attachments (at most [`MAX_COLOR_ATTACHMENTS`](crate::ext::MAX_COLOR_ATTACHMENTS)).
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
