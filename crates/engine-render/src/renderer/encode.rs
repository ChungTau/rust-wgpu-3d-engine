//! Frame encoding: the instance buffer, frame globals, the main pass over
//! the sorted draw list and the frame hooks around it.

use std::time::Instant;

use engine_core::color::linear_to_srgb;
use engine_core::Color;

use super::mirrors::{Group2Bind, Mirrors};
use super::samples::SampleKey;
use super::shared::create_buffer;
use super::{RenderStats, Renderer};
use crate::draw_list;
use crate::error::RenderError;
use crate::hooks::{FrameContext, FrameHooks};
use crate::pipeline::TargetKey;
use crate::scene::Scene;
use crate::target::{AttachmentKey, FrameTarget};
use crate::uniforms::{FrameGlobals, FrameGlobalsInput, InstanceRecord, INSTANCE_STRIDE};
use crate::upload::UploadQueue;

/// Zeros for the part of an immediate data block a node does not cover.
static IMMEDIATE_ZEROS: [u8; crate::shader::MAX_IMMEDIATE_SIZE as usize] =
    [0; crate::shader::MAX_IMMEDIATE_SIZE as usize];

/// The result of [`Renderer::encode`]: an unsubmitted command buffer.
#[derive(Debug)]
pub struct EncodedFrame {
    /// The recorded commands. Flush the frame's [`UploadQueue`] first, then
    /// submit these.
    pub commands: wgpu::CommandBuffer,
    /// What was recorded.
    pub stats: RenderStats,
}

/// Whether the built-in shaders must apply the sRGB transfer function
/// themselves for a target of this format (8/10-bit UNORM colour formats
/// without an sRGB view).
pub fn needs_manual_srgb(format: wgpu::TextureFormat) -> bool {
    matches!(
        format,
        wgpu::TextureFormat::Rgba8Unorm
            | wgpu::TextureFormat::Bgra8Unorm
            | wgpu::TextureFormat::Rgb10a2Unorm
    )
}

fn clear_color(color: Color, encode: bool) -> wgpu::Color {
    let f = |c: f32| {
        if encode {
            f64::from(linear_to_srgb(c.clamp(0.0, 1.0)))
        } else {
            f64::from(c)
        }
    };
    wgpu::Color {
        r: f(color.r),
        g: f(color.g),
        b: f(color.b),
        a: f64::from(color.a),
    }
}

fn mul_color(a: Color, b: Color) -> Color {
    Color::new(a.r * b.r, a.g * b.g, a.b * b.b, a.a * b.a)
}

impl Renderer {
    /// Encodes one frame of `scene` into `target`.
    ///
    /// Resources that changed since the last call are (re)created and
    /// their bytes staged in `uploads`, together with the frame globals and
    /// instance data. `hooks` run before and after the main pass. Nothing
    /// is submitted: flush `uploads` with
    /// [`UploadQueue::flush`] and then submit
    /// [`EncodedFrame::commands`]. Calling `encode` again with the same
    /// queue before flushing it is an error ([`RenderError::PendingUploads`]).
    /// If a frame is abandoned (or `encode` fails), call
    /// [`UploadQueue::discard`]; the next encode then re-creates every GPU
    /// resource so nothing references unwritten data.
    ///
    /// Nodes whose mesh, material, shader or pipeline is unavailable are
    /// skipped (counted in [`RenderStats::nodes_skipped`], details via
    /// [`Renderer::take_errors`]); the frame is still produced.
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        scene: &mut Scene,
        target: &FrameTarget<'_>,
        hooks: &mut dyn FrameHooks,
        uploads: &mut UploadQueue,
    ) -> Result<EncodedFrame, RenderError> {
        let max = device.limits().max_texture_dimension_2d;
        if target.width == 0 || target.height == 0 || target.width > max || target.height > max {
            return Err(RenderError::InvalidTarget(format!(
                "size {}x{} (allowed 1..={max})",
                target.width, target.height
            )));
        }
        let started = Instant::now();
        let mark = (uploads.id(), uploads.flush_count());
        if self.last_upload_mark == Some(mark) && !uploads.is_empty() {
            return Err(RenderError::PendingUploads);
        }
        if self.device.as_ref() != Some(device) {
            self.invalidate_device();
            self.device = Some(device.clone());
        }
        let capacities_before = (self.draws.capacity(), uploads.capacities());
        let staged_before = uploads.pending_bytes();

        if self.last_upload_mark == Some(mark) {
            // The previous frame's uploads were discarded rather than
            // flushed: re-create everything so no mirror references
            // unwritten data.
            self.core = None;
            self.mirrors = Mirrors::default();
            self.synced_revision = 0;
            self.synced_removal_epoch = 0;
        }
        self.ensure_core(device, uploads);
        self.sync_resources(device, scene, uploads);
        // Mark the queue now: if this encode fails below and the caller
        // discards the queue, the next encode re-uploads everything.
        self.last_upload_mark = Some((uploads.id(), uploads.flush_count()));

        let intermediate = hooks.intermediate_format();
        let main_format = intermediate.unwrap_or(target.format);
        let attachment_key = AttachmentKey {
            width: target.width,
            height: target.height,
            color: main_format,
            requested_samples: self.settings.sample_count,
            depth: self.settings.depth_format,
            intermediate,
        };
        let reallocated = self
            .attachments
            .ensure(device, attachment_key)
            .map_err(RenderError::InvalidTarget)?;
        self.resolved_samples = Some((
            SampleKey {
                color: main_format,
                depth: self.settings.depth_format,
                requested: self.settings.sample_count,
            },
            self.attachments.samples,
        ));
        // A new intermediate view, or the caller's view (which can be a
        // different one every frame), is a new scene colour.
        if reallocated || self.attachments.intermediate.is_none() {
            self.scene_color_generation += 1;
        }
        let scene_color_generation = self.scene_color_generation;
        let target_key = TargetKey {
            color: main_format,
            depth: self.settings.depth_format,
            samples: self.attachments.samples,
        };

        let mut stats = RenderStats {
            sample_count: self.attachments.samples,
            ..RenderStats::default()
        };
        self.build_draws(device, scene, target_key, &mut stats);
        draw_list::sort(&mut self.draws);

        let Some(core) = self.core.as_mut() else {
            return Err(RenderError::InvalidTarget(
                "renderer core missing".to_owned(),
            ));
        };

        // Instance data, written in sorted draw order.
        let total_instances: u64 = self.draws.iter().map(|d| u64::from(d.instances)).sum();
        let instance_bytes = total_instances * INSTANCE_STRIDE;
        if instance_bytes > core.instance_capacity {
            let capacity = instance_bytes.max(core.instance_capacity * 2);
            core.instances = create_buffer(
                device,
                "engine instances",
                capacity,
                wgpu::BufferUsages::VERTEX,
            );
            core.instance_capacity = capacity;
        }
        let draws = &self.draws;
        let nodes = &scene.nodes;
        uploads.stage_buffer_with(&core.instances, 0, instance_bytes as usize, |dst| {
            let mut offset = 0;
            let mut write = |record: InstanceRecord| {
                dst[offset..offset + INSTANCE_STRIDE as usize]
                    .copy_from_slice(bytemuck::bytes_of(&record));
                offset += INSTANCE_STRIDE as usize;
            };
            for draw in draws {
                let Some(node) = nodes.get_by_index(draw.node) else {
                    continue;
                };
                match &node.instances {
                    None => write(InstanceRecord::new(&node.transform, node.tint)),
                    Some(instances) => {
                        for instance in instances {
                            write(InstanceRecord::new(
                                &(node.transform * instance.transform),
                                mul_color(node.tint, instance.tint),
                            ));
                        }
                    }
                }
            }
        })?;

        let encode_srgb = needs_manual_srgb(main_format);
        let globals = FrameGlobals::new(&FrameGlobalsInput {
            camera: scene.camera(),
            ambient: scene.ambient(),
            directional: scene.directional(),
            width: target.width,
            height: target.height,
            time_seconds: self.time_seconds,
            encode_srgb,
            frame_index: self.frame_index,
        });
        uploads.stage_buffer(&core.frame_buffer, 0, bytemuck::bytes_of(&globals))?;

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("engine frame"),
        });
        let scene_color = self
            .attachments
            .intermediate
            .as_ref()
            .unwrap_or(target.color_view);
        let core = &*core;
        hooks.before_main_pass(&mut FrameContext {
            device,
            encoder: &mut encoder,
            uploads,
            output_view: target.color_view,
            output_format: target.format,
            width: target.width,
            height: target.height,
            scene_color,
            scene_color_format: main_format,
            scene_color_generation,
            frame_globals: &core.frame_group,
            frame_globals_layout: &core.frame_layout,
            scene,
            time_seconds: self.time_seconds,
            frame_index: self.frame_index,
            mirrors: &self.mirrors,
        });

        {
            let (view, resolve_target, store) = match &self.attachments.msaa {
                Some(msaa) => (msaa, Some(scene_color), wgpu::StoreOp::Discard),
                None => (scene_color, None, wgpu::StoreOp::Store),
            };
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("engine main pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(clear_color(scene.clear_color(), encode_srgb)),
                        store,
                    },
                })],
                depth_stencil_attachment: self.attachments.depth.as_ref().map(|depth| {
                    wgpu::RenderPassDepthStencilAttachment {
                        view: depth,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(1.0),
                            store: wgpu::StoreOp::Discard,
                        }),
                        stencil_ops: None,
                    }
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_bind_group(0, Some(&core.frame_group), &[]);
            if instance_bytes > 0 {
                pass.set_vertex_buffer(1, core.instances.slice(..instance_bytes));
            }
            let mut current_pipeline = u32::MAX;
            let mut current_material = u32::MAX;
            let mut current_mesh = u32::MAX;
            // Immediate data last written: (block size, source node). The
            // pass keeps it across pipeline changes, so a draw needing the
            // same bytes for a block of the same size writes nothing.
            let mut current_immediates: Option<(u32, Option<u32>)> = None;
            for batch in draw_list::batches(&self.draws) {
                let (Some(Some(pipeline)), Some(Some(material)), Some(Some(mesh))) = (
                    self.pipelines
                        .entries
                        .get(batch.pipeline as usize)
                        .map(|e| e.pipeline.as_ref().map(|p| (p, e.needs_defaults))),
                    self.mirrors
                        .materials
                        .get(batch.material as usize)
                        .map(|m| m.as_ref().and_then(|m| m.gpu.as_ref())),
                    self.mirrors
                        .meshes
                        .get(batch.mesh as usize)
                        .map(Option::as_ref),
                ) else {
                    continue;
                };
                if batch.pipeline != current_pipeline {
                    pass.set_pipeline(pipeline.0);
                    if pipeline.1 {
                        pass.set_vertex_buffer(2, core.defaults_buffer.slice(..));
                    }
                    current_pipeline = batch.pipeline;
                    stats.pipeline_switches += 1;
                }
                let immediate_size = self.pipelines.entries[batch.pipeline as usize].immediate_size;
                if immediate_size > 0
                    && current_immediates != Some((immediate_size, batch.immediates))
                {
                    let data = batch
                        .immediates
                        .and_then(|node| scene.nodes.get_by_index(node))
                        .and_then(|node| node.immediates.as_ref())
                        .map_or(&[][..], |data| data.as_bytes());
                    // Every byte of the block must be written before a
                    // draw; what the node's data does not cover is zero.
                    let size = immediate_size as usize;
                    let len = data.len().min(size);
                    if len > 0 {
                        pass.set_immediates(0, &data[..len]);
                    }
                    if len < size {
                        pass.set_immediates(len as u32, &IMMEDIATE_ZEROS[..size - len]);
                    }
                    current_immediates = Some((immediate_size, batch.immediates));
                    stats.immediate_writes += 1;
                }
                if batch.material != current_material {
                    pass.set_bind_group(1, Some(&material.group1), &[]);
                    match &material.group2 {
                        Group2Bind::None => {}
                        Group2Bind::Owned(g) => pass.set_bind_group(2, Some(g), &[]),
                        Group2Bind::Raw(g) => pass.set_bind_group(2, Some(&**g), &[]),
                    }
                    current_material = batch.material;
                }
                if batch.mesh != current_mesh {
                    pass.set_vertex_buffer(0, mesh.vertex.slice(..));
                    if let Some((buffer, format)) = &mesh.index {
                        pass.set_index_buffer(buffer.slice(..), *format);
                    }
                    current_mesh = batch.mesh;
                }
                let instances = batch.first_instance..batch.first_instance + batch.instance_count;
                if mesh.index.is_some() {
                    pass.draw_indexed(0..mesh.element_count, 0, instances);
                } else {
                    pass.draw(0..mesh.element_count, instances);
                }
                stats.draw_calls += 1;
                stats.instances += batch.instance_count;
                stats.triangles += mesh.triangles * u64::from(batch.instance_count);
            }
        }

        hooks.after_main_pass(&mut FrameContext {
            device,
            encoder: &mut encoder,
            uploads,
            output_view: target.color_view,
            output_format: target.format,
            width: target.width,
            height: target.height,
            scene_color,
            scene_color_format: main_format,
            scene_color_generation,
            frame_globals: &core.frame_group,
            frame_globals_layout: &core.frame_layout,
            scene,
            time_seconds: self.time_seconds,
            frame_index: self.frame_index,
            mirrors: &self.mirrors,
        });

        stats.upload_bytes = uploads.pending_bytes().saturating_sub(staged_before);
        if (self.draws.capacity(), uploads.capacities()) != capacities_before {
            self.scratch_growth += 1;
        }
        self.frame_index += 1;
        self.last_upload_mark = Some((uploads.id(), uploads.flush_count()));
        let commands = encoder.finish();
        stats.encode_time = started.elapsed();
        Ok(EncodedFrame { commands, stats })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manual_srgb_only_for_unorm_display_formats() {
        assert!(needs_manual_srgb(wgpu::TextureFormat::Rgba8Unorm));
        assert!(needs_manual_srgb(wgpu::TextureFormat::Bgra8Unorm));
        assert!(!needs_manual_srgb(wgpu::TextureFormat::Rgba8UnormSrgb));
        assert!(!needs_manual_srgb(wgpu::TextureFormat::Bgra8UnormSrgb));
        assert!(!needs_manual_srgb(wgpu::TextureFormat::Rgba16Float));
    }

    #[test]
    fn clear_color_is_encoded_for_unorm_targets() {
        let c = clear_color(Color::rgb(0.5, 0.0, 1.0), true);
        assert!((c.r - 0.7353).abs() < 1e-3, "{c:?}");
        assert!(
            c.g.abs() < 1e-6 && (c.b - 1.0).abs() < 1e-6 && c.a == 1.0,
            "{c:?}"
        );
        let raw = clear_color(Color::rgb(0.5, 0.0, 1.0), false);
        assert_eq!(raw.r, 0.5);
    }
}
