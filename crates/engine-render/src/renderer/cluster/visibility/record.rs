//! Preflight visibility as one transaction, then encode both replacement passes.

use super::super::{ClusterPlan, Input, gpu, oracle};
use super::{Frozen, Renderer, inputs};
use crate::draw_list::Batch;
use crate::error::RenderError;
use crate::renderer::streaming::stream_error;
use crate::renderer::streaming::visibility::{Recorded, Size};
use crate::renderer::timestamps::Destination;
use crate::renderer::visibility::render::{BindInput, PassBindings, PassPipelines, Pipelines};
use crate::renderer::{
    AttachmentLoad, FrameAttachment, FrameDiagnostics, FramePass, FrameResource, FrameWork,
};
use crate::streaming::cluster::ClusterMode;
use crate::streaming::session::{SessionError, TableCharge};
use crate::upload::UploadQueue;
use crate::visibility::{
    FramePlan, FrameProductKind as ProductKind, FrameProducts, ProductDescriptions, VisibilityMode,
    VisibilityReason, VisibilityStats,
};

pub(in crate::renderer) struct Passes {
    frozen: Frozen,
    pipes: PassPipelines,
    binds: PassBindings,
    recorded: Recorded,
    color: wgpu::TextureView,
    work: (u32, u64),
}

pub(in crate::renderer) struct Target<'a> {
    pub(in crate::renderer) frame: FramePlan,
    pub(in crate::renderer) color: &'a wgpu::TextureView,
    pub(in crate::renderer) compatible: bool,
}

impl Renderer {
    pub(in crate::renderer) fn prepare_visibility(
        &mut self,
        device: &wgpu::Device,
        uploads: &mut UploadQueue,
        input: &Input<'_>,
        target: Target<'_>,
        cluster: Option<&ClusterPlan>,
        kind: impl Fn(&Renderer, &Batch) -> Option<bool>,
    ) -> Result<Option<Passes>, RenderError> {
        let Some(state) = &self.visibility else {
            return Ok(None);
        };
        let frame = target.frame;
        let mut stats = VisibilityStats {
            frame: frame.frame,
            attempt: frame.attempt,
            requested: state.mode(),
            effective: VisibilityMode::Forward,
            reason: VisibilityReason::Reference,
            input: if let Some(existing) = cluster {
                let (_, args, _) = existing.visibility_slots();
                if args.is_some() {
                    ClusterMode::Indirect
                } else {
                    ClusterMode::CpuOracle
                }
            } else {
                ClusterMode::Direct
            },
            slots: 0,
            draws: 0,
            pages: 0,
            triangles: 0,
            attachment_bytes: 0,
            table_bytes: 0,
            index_bytes: 0,
            upload_bytes: 0,
            readback_bytes: 0,
        };
        let mut result = None;
        let mut products = FrameProducts::forward(&frame, target.color);
        if state.mode() == VisibilityMode::Visibility {
            match self.try_visibility(device, uploads, input, target, cluster, kind)? {
                Ok(ready) => {
                    stats = ready.stats(frame, stats);
                    products = ready.products;
                    result = Some(ready.passes);
                }
                Err(reason) => stats.reason = reason,
            }
        }
        if let Some(state) = &mut self.visibility {
            state.finish_recording(stats, products);
        }
        Ok(result)
    }

    fn try_visibility(
        &mut self,
        device: &wgpu::Device,
        uploads: &mut UploadQueue,
        input: &Input<'_>,
        target: Target<'_>,
        cluster: Option<&ClusterPlan>,
        kind: impl Fn(&Renderer, &Batch) -> Option<bool>,
    ) -> Result<Result<Ready, VisibilityReason>, RenderError> {
        let frame = &target.frame;
        let (frozen, size, limit, cut) =
            match self.visibility_inputs(device, input, &target, cluster, kind) {
                Ok(value) => value,
                Err(reason) => return Ok(Err(reason)),
            };
        let physical = match frozen.physical(cut) {
            Ok(physical) => physical,
            Err(reason) => return Ok(Err(reason)),
        };
        if let Err(reason) = frozen.validate(self, input.scene, cut, frame, &physical) {
            return Ok(Err(reason));
        }
        if physical
            .iter()
            .flatten()
            .any(|page| page.lease().bytes() > limit)
        {
            return Ok(Err(VisibilityReason::UnsupportedDevice));
        }
        let (base, sampler, pin) =
            match inputs::materials(self, input.scene, &frozen.table.materials) {
                Ok(base) => (
                    base.sampled.view.clone(),
                    base.sampler.clone(),
                    crate::renderer::streaming::TexturePin {
                        handle: base.pin.handle,
                        lease: base.pin.lease.clone(),
                        epoch: base.pin.epoch,
                    },
                ),
                Err(reason) => return Ok(Err(reason)),
            };
        let page_count = frozen.table.pages.len();
        let buffers = match inputs::page_buffers(page_count, &physical) {
            Ok(buffers) => buffers,
            Err(reason) => return Ok(Err(reason)),
        };
        let pin_charge = match self.charge_visibility_pins(frame, cut, page_count) {
            Ok(charge) => charge,
            Err(reason) => return Ok(Err(reason)),
        };
        let mut pins = match frozen.pins(self, cut, &physical) {
            Ok(pins) => pins,
            Err(reason) => return Ok(Err(reason)),
        };
        let (Some(stream), Some(state), Some(core), Some(batch)) = (
            &mut self.streaming,
            &mut self.visibility,
            &self.core,
            &self.pending,
        ) else {
            return Ok(Err(VisibilityReason::NoSession));
        };
        let pipes = match Pipelines::get(
            &mut state.pipelines,
            device,
            &core.frame_layout,
            frame.format,
            page_count as u32,
        ) {
            Ok(pipes) => pipes,
            Err(reason) => return Ok(Err(reason)),
        };
        let reserved = match stream.reserve_visibility(device, size) {
            Ok(reserved) => reserved,
            Err(reason) => return Ok(Err(reason)),
        };
        if reserved.identity() != (frame.frame, frame.attempt) {
            return Ok(Err(VisibilityReason::Stale));
        }
        let packed = match frozen.pack(size.table_bytes) {
            Ok(bytes) => bytes,
            Err(reason) => return Ok(Err(reason)),
        };
        let (binds, color, products) = {
            let mut products = FrameProducts::new(frame);
            let mut usage =
                wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT;
            if size.diagnostic {
                usage |= wgpu::TextureUsages::COPY_SRC;
            }
            if products.borrow_color(target.color).is_err()
                || products
                    .insert(
                        ProductKind::Id,
                        &reserved.images.id,
                        &reserved.images.id_lease,
                        wgpu::TextureFormat::Rg32Uint,
                        size.extent,
                        usage,
                    )
                    .is_err()
                || products
                    .insert(
                        ProductKind::Depth,
                        &reserved.images.depth,
                        &reserved.images.depth_lease,
                        wgpu::TextureFormat::Depth32Float,
                        size.extent,
                        usage,
                    )
                    .is_err()
            {
                return Ok(Err(VisibilityReason::Format));
            }
            let (Ok(id), Ok(depth), Some(color)) = (
                products.require(ProductKind::Id, wgpu::TextureUsages::TEXTURE_BINDING),
                products.require(ProductKind::Depth, wgpu::TextureUsages::TEXTURE_BINDING),
                products.color_attachment(),
            ) else {
                return Ok(Err(VisibilityReason::Format));
            };
            if size.diagnostic
                && (products
                    .require(ProductKind::Id, wgpu::TextureUsages::COPY_SRC)
                    .is_err()
                    || products
                        .require(ProductKind::Depth, wgpu::TextureUsages::COPY_SRC)
                        .is_err())
            {
                return Ok(Err(VisibilityReason::Format));
            }
            let binds = match pipes.bind(
                device,
                BindInput {
                    table: &reserved.table,
                    pages: &buffers[..page_count],
                    id,
                    depth,
                    base: &base,
                    sampler: &sampler,
                },
            ) {
                Ok(binds) => binds,
                Err(reason) => return Ok(Err(reason)),
            };
            (binds, color.raw.clone(), products.descriptions())
        };

        // The selected read is queued only after everything above can succeed.
        pins.color_write = true;
        stream.queue_texture_pin(&mut pins, &pin)?;
        let recorded = stream.commit_visibility(uploads, &batch.ticket, reserved, packed, &pins)?;
        drop(pin_charge);
        #[cfg(test)]
        if size.diagnostic {
            state.capture = false;
            let lease = recorded
                .diagnostic()
                .ok_or_else(|| stream_error(SessionError::FrameState))?;
            state.diagnostic = Some((frame.frame, frame.attempt, lease));
        }
        let work = frozen.work();
        Ok(Ok(Ready {
            size,
            products,
            passes: Passes {
                frozen,
                pipes,
                binds,
                recorded,
                color,
                work,
            },
        }))
    }

    fn visibility_inputs<'a>(
        &self,
        device: &wgpu::Device,
        input: &Input<'a>,
        target: &Target<'_>,
        cluster: Option<&ClusterPlan>,
        kind: impl Fn(&Renderer, &Batch) -> Option<bool>,
    ) -> Result<
        (
            Frozen,
            Size,
            u64,
            &'a crate::streaming::geometry::ResidentCut,
        ),
        VisibilityReason,
    > {
        let frame = &target.frame;
        if !target.compatible
            || !input.compatible
            || frame.samples != 1
            || input.output.settings.depth_format != Some(wgpu::TextureFormat::Depth32Float)
            || frame.intermediate_format.is_some()
            || frame.allocation != frame.output
            || frame.content != [0, 0, frame.output[0], frame.output[1]]
        {
            return Err(VisibilityReason::UnsupportedFrame);
        }
        if !matches!(
            frame.format,
            wgpu::TextureFormat::Rgba8Unorm
                | wgpu::TextureFormat::Rgba8UnormSrgb
                | wgpu::TextureFormat::Bgra8Unorm
                | wgpu::TextureFormat::Bgra8UnormSrgb
        ) {
            return Err(VisibilityReason::Format);
        }
        let state = self
            .visibility
            .as_deref()
            .ok_or(VisibilityReason::Disabled)?;
        let caps = state
            .caps()
            .filter(|caps| caps.matches_device(device))
            .ok_or(VisibilityReason::UnsupportedDevice)?;
        let flags = wgpu::DownlevelFlags::VERTEX_STORAGE | wgpu::DownlevelFlags::FRAGMENT_STORAGE;
        if !caps.downlevel_flags().contains(flags) {
            return Err(VisibilityReason::UnsupportedDevice);
        }
        let usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
        if [
            wgpu::TextureFormat::Rg32Uint,
            wgpu::TextureFormat::Depth32Float,
        ]
        .into_iter()
        .any(|format| {
            caps.format_features(format)
                .is_none_or(|format| !format.allowed_usages.contains(usage))
        }) {
            return Err(VisibilityReason::Format);
        }
        let frozen = self.freeze_visibility(input, frame, cluster, kind)?;
        let (table_bytes, sequence_words) = frozen.table_size()?;
        let limits = caps.limits();
        let storage = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        if limits.max_bind_groups < 2
            || limits.max_bindings_per_bind_group < 8
            || limits.max_storage_buffers_per_shader_stage
                < 2.max(1 + frozen.table.pages.len() as u32)
            || limits.max_uniform_buffers_per_shader_stage < 1
            || limits.max_sampled_textures_per_shader_stage < 3
            || limits.max_samplers_per_shader_stage < 1
            || limits.max_color_attachments < 1
            || limits.max_color_attachment_bytes_per_sample < 8
            || limits.max_vertex_attributes < 1
            || limits.max_vertex_buffers < 1
            || limits.max_vertex_buffer_array_stride < 4
            || frame
                .output
                .into_iter()
                .any(|size| size == 0 || size > limits.max_texture_dimension_2d)
            || table_bytes > storage
            || u64::from(sequence_words) * 4 > limits.max_buffer_size
        {
            return Err(VisibilityReason::UnsupportedDevice);
        }
        #[cfg(test)]
        let diagnostic = state.capture;
        #[cfg(not(test))]
        let diagnostic = false;
        let size = Size {
            extent: frame.allocation,
            table_bytes,
            sequence_words,
            diagnostic,
        };
        Ok((
            frozen,
            size,
            storage,
            input.cut.ok_or(VisibilityReason::NoCut)?,
        ))
    }

    fn charge_visibility_pins(
        &self,
        frame: &FramePlan,
        cut: &crate::streaming::geometry::ResidentCut,
        pages: usize,
    ) -> Result<TableCharge, VisibilityReason> {
        let (session, _, _) = self
            .streaming
            .as_deref()
            .and_then(|stream| stream.cluster_inputs())
            .ok_or(VisibilityReason::NoSession)?;
        let bytes = cut.draw_page_count() * std::mem::size_of::<usize>()
            + pages * std::mem::size_of::<crate::renderer::streaming::GeometryDrawPin>()
            + std::mem::size_of::<crate::TextureHandle>();
        session
            .reserve_cluster_table(frame.frame.device_generation, bytes as u64)
            .map_err(|_| VisibilityReason::Budget)
    }
}

struct Ready {
    size: Size,
    products: ProductDescriptions,
    passes: Passes,
}

impl Ready {
    fn stats(&self, frame: FramePlan, base: VisibilityStats) -> VisibilityStats {
        let pages = self.passes.frozen.table.pages.len() as u32;
        let slots = self.passes.frozen.table.slots.len() as u32;
        let (draws, triangles) = self.passes.work;
        let index_bytes = u64::from(self.size.sequence_words) * 4;
        VisibilityStats {
            effective: VisibilityMode::Visibility,
            reason: VisibilityReason::None,
            input: self.passes.frozen.mode(),
            slots,
            draws,
            pages,
            triangles,
            attachment_bytes: u64::from(frame.allocation[0]) * u64::from(frame.allocation[1]) * 12,
            table_bytes: self.size.table_bytes,
            index_bytes,
            upload_bytes: self.size.table_bytes + index_bytes,
            readback_bytes: self.size.diagnostic_bytes().unwrap_or(0),
            ..base
        }
    }
}

impl Passes {
    pub(in crate::renderer) fn work(&self) -> (u32, u64, u32) {
        (
            self.work.0,
            self.work.1,
            self.frozen.table.placements.len() as u32,
        )
    }

    pub(in crate::renderer) fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        globals: &wgpu::BindGroup,
        clear: wgpu::Color,
        timestamps: Option<&Destination>,
        cluster_commands: bool,
        mut diagnostics: Option<&mut FrameDiagnostics>,
    ) -> Result<(), RenderError> {
        let work = self.identify(encoder, globals, timestamps)?;
        if let Some(diagnostics) = &mut diagnostics {
            diagnostics.record(
                FramePass::VisibilityIdentify,
                1,
                if cluster_commands {
                    &[FrameResource::ClusterCulling]
                } else {
                    &[]
                },
                &[],
                &[
                    Some(FrameAttachment::stored(
                        FrameResource::VisibilityId,
                        AttachmentLoad::Clear,
                    )),
                    Some(FrameAttachment::stored(
                        FrameResource::Depth,
                        AttachmentLoad::Clear,
                    )),
                ],
                work,
            );
        }
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("visibility PBR resolve"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.color,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(clear),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: timestamps.map(|d| d.pass_writes(false, true)),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(self.pipes.resolve());
            pass.set_bind_group(0, globals, &[]);
            pass.set_bind_group(1, &self.binds.resolve, &[]);
            pass.draw(0..3, 0..1);
        }
        let copied = self.recorded.encode_copy(encoder);
        if let Some(diagnostics) = &mut diagnostics {
            diagnostics.record(
                FramePass::VisibilityResolve,
                1,
                &[FrameResource::VisibilityId, FrameResource::Depth],
                &[],
                &[Some(FrameAttachment::stored(
                    FrameResource::Output,
                    AttachmentLoad::Clear,
                ))],
                FrameWork {
                    bind_group_calls: 2,
                    ..FrameWork::fullscreen(1)
                },
            );
            if copied {
                diagnostics.record(
                    FramePass::VisibilityReadback,
                    2,
                    &[FrameResource::VisibilityId, FrameResource::Depth],
                    &[FrameResource::Readback],
                    &[],
                    FrameWork::default(),
                );
            }
        }
        Ok(())
    }

    fn identify(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        globals: &wgpu::BindGroup,
        timestamps: Option<&Destination>,
    ) -> Result<FrameWork, RenderError> {
        let mut work = FrameWork {
            pipeline_binds: 1,
            bind_group_calls: 1,
            ..FrameWork::default()
        };
        let invalid = || stream_error(SessionError::InvalidUse);
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("visibility ID and depth"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &self.recorded.images.id,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.recorded.images.depth,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: timestamps.map(|d| d.pass_writes(true, false)),
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(self.pipes.identify());
        pass.set_bind_group(0, globals, &[]);
        let sequence = &self.recorded.sequence;
        pass.set_index_buffer(sequence.slice(..), wgpu::IndexFormat::Uint32);
        let table = &self.frozen.table;
        let args = self
            .frozen
            .arguments
            .as_ref()
            .map(|lease| {
                lease
                    .downcast_resource::<wgpu::Buffer>()
                    .ok_or_else(invalid)
            })
            .transpose()?;
        let mut current = None;
        for run in &table.runs {
            if current != Some(run.page) {
                let group = self
                    .binds
                    .id
                    .get(run.page as usize)
                    .and_then(Option::as_ref)
                    .ok_or_else(invalid)?;
                pass.set_bind_group(1, group, &[]);
                work.bind_group_calls += 1;
                current = Some(run.page);
            }
            for id in run.slots.clone() {
                let meshlet = table.slots.get(id as usize).ok_or_else(invalid)?.meshlet;
                if self
                    .frozen
                    .oracle
                    .is_some_and(|vp| oracle::direct_args(table, vp, id)[1] == 0)
                {
                    continue;
                }
                work.draws += 1;
                let offset = u64::from(id) * 4;
                pass.set_vertex_buffer(0, sequence.slice(offset..offset + 4));
                if let Some(args) = args {
                    pass.draw_indexed_indirect(args, u64::from(id) * gpu::ARG_BYTES);
                } else {
                    pass.draw_indexed(
                        meshlet.first_index..meshlet.first_index + meshlet.index_count,
                        0,
                        0..1,
                    );
                }
            }
        }
        Ok(work)
    }
}
