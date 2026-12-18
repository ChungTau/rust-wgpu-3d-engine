use std::ops::{Range, RangeBounds};

use super::super::validation::byte_range;
use super::super::{
    check, BindGroupRef, BufferRef, ComputePipeline, Refusals, RenderPassDesc, RenderPipeline,
    MAX_COLOR_ATTACHMENTS,
};
use super::Recorder;

impl<'a> Recorder<'a> {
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
