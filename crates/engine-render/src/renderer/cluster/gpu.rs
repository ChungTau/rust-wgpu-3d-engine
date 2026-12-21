//! Fixed little-endian records consumed by the private compute shader.

use crate::renderer::precache::metrics::PipelineDevice;

use engine_core::{Aabb, glam::Mat4};

use super::table::{ClusterTable, FeedbackProjection};
use crate::streaming::cluster::{ClusterReason, TargetHint};

pub(in crate::renderer) const ARG_BYTES: u64 = 20;
pub(in crate::renderer) const PARAM_BYTES: u64 = 256;
pub(in crate::renderer) const HEADER_WORDS: u32 = 4;
const WORKGROUP_SIZE: u32 = 64;
const MODEL_WORDS: u32 = 16;
const ROW_WORDS: u32 = 12;
const PROJECTION_WORDS: u32 = 8;

const CULL: u32 = 1;
const GEOMETRY: u32 = 2;
const MIP: u32 = 4;

#[derive(Clone, Copy)]
pub(in crate::renderer) struct GpuView {
    pub(in crate::renderer) vp: Mat4,
    pub(in crate::renderer) view: Mat4,
    pub(in crate::renderer) projection: Mat4,
    pub(in crate::renderer) extent: [u32; 2],
    pub(in crate::renderer) perspective: bool,
    pub(in crate::renderer) near: f32,
    pub(in crate::renderer) bias: f32,
}

#[derive(Clone, Copy)]
pub(in crate::renderer) struct Layout {
    pub(in crate::renderer) slots: u32,
    pub(in crate::renderer) residents: u32,
    pub(in crate::renderer) keys: u32,
    pub(in crate::renderer) report_words: u32,
    pub(in crate::renderer) words: u32,
    row_start: u32,
    projection_start: u32,
    bit_start: u32,
}

impl Layout {
    pub(super) fn new(table: &ClusterTable, feedback: bool) -> Result<Self, ClusterReason> {
        let rows = table
            .feedback
            .as_ref()
            .filter(|rows| feedback && rows.dictionary.len() != 0);
        let placements = as_word(table.placements.len())?;
        let residents = as_word(table.slots.len())?;
        let extra = as_word(rows.map_or(0, |rows| rows.rows.len()))?;
        let bit_refs = as_word(rows.map_or(0, |rows| rows.bits.len()))?;
        let keys = as_word(rows.map_or(0, |rows| rows.dictionary.len()))?;
        let slots = add(residents, extra)?;
        if placements == 0 || residents == 0 {
            return Err(ClusterReason::NoEligibleBatches);
        }
        let row_start = mul(placements, MODEL_WORDS)?;
        let projection_start = add(row_start, mul(slots, ROW_WORDS)?)?;
        let bit_start = add(projection_start, mul(extra, PROJECTION_WORDS)?)?;
        let words = add(bit_start, bit_refs)?;
        let report_words = add(HEADER_WORDS, keys.div_ceil(32))?;
        Ok(Self {
            slots,
            residents,
            keys,
            report_words,
            words,
            row_start,
            projection_start,
            bit_start,
        })
    }

    pub(in crate::renderer) fn groups(self) -> u32 {
        self.slots.div_ceil(WORKGROUP_SIZE)
    }

    pub(in crate::renderer) fn table_bytes(self) -> u64 {
        u64::from(self.words) * 4
    }

    pub(in crate::renderer) fn argument_bytes(self) -> u64 {
        u64::from(self.slots) * ARG_BYTES
    }

    pub(in crate::renderer) fn feedback_bytes(self) -> u64 {
        u64::from(self.report_words) * 4
    }

    pub(in crate::renderer) fn check_device(
        self,
        limits: &wgpu::Limits,
    ) -> Result<(), ClusterReason> {
        let storage_max = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        if limits.max_bind_groups < 1
            || limits.max_bindings_per_bind_group < 4
            || limits.max_storage_buffers_per_shader_stage < 3
            || limits.max_uniform_buffers_per_shader_stage < 1
            || limits.max_uniform_buffer_binding_size < PARAM_BYTES
            || limits.max_buffer_size < PARAM_BYTES
            || limits.max_compute_invocations_per_workgroup < WORKGROUP_SIZE
            || limits.max_compute_workgroup_size_x < WORKGROUP_SIZE
            || self.groups() > limits.max_compute_workgroups_per_dimension
            || [
                self.table_bytes(),
                self.argument_bytes(),
                self.feedback_bytes(),
            ]
            .into_iter()
            .any(|size| size > storage_max)
        {
            return Err(ClusterReason::Limit);
        }
        Ok(())
    }

    pub(in crate::renderer) fn params(self, view: GpuView) -> Vec<u8> {
        let mut out = Vec::with_capacity(PARAM_BYTES as usize);
        for matrix in [view.vp, view.view, view.projection] {
            push_floats(&mut out, matrix.to_cols_array());
        }
        push_words(
            &mut out,
            [self.slots, self.residents, self.keys, self.report_words],
        );
        push_words(
            &mut out,
            [
                self.row_start,
                self.projection_start,
                self.bit_start,
                self.words,
            ],
        );
        push_words(
            &mut out,
            [
                view.extent[0],
                view.extent[1],
                u32::from(view.perspective),
                0,
            ],
        );
        push_floats(&mut out, [view.near, view.bias, 0.0, 0.0]);
        out
    }

    pub(super) fn pack(self, table: &ClusterTable) -> Result<Vec<u8>, ClusterReason> {
        let mut out = Vec::new();
        let bytes = usize::try_from(self.table_bytes()).map_err(|_| ClusterReason::Limit)?;
        out.try_reserve_exact(bytes)
            .map_err(|_| ClusterReason::Budget)?;
        for placement in &table.placements {
            push_floats(&mut out, placement.model.to_cols_array());
        }
        for slot in &table.slots {
            let run = table
                .runs
                .get(slot.run as usize)
                .ok_or(ClusterReason::StaleInput)?;
            let placement = table
                .placements
                .get(run.placement as usize)
                .ok_or(ClusterReason::StaleInput)?;
            push_row(
                &mut out,
                slot.meshlet.bounds,
                run.placement,
                u32::from(placement.cull) * CULL,
                [slot.meshlet.first_index, slot.meshlet.index_count, 0, 0],
            );
        }
        if self.keys > 0 {
            let feedback = table.feedback.as_ref().ok_or(ClusterReason::StaleInput)?;
            for row in &feedback.rows {
                let kind = match row.projection {
                    FeedbackProjection::Geometry { .. } => GEOMETRY,
                    FeedbackProjection::Mip { .. } => MIP,
                };
                if row.placement as usize >= table.placements.len()
                    || row.requests.is_empty()
                    || row.requests.end as usize > feedback.bits.len()
                {
                    return Err(ClusterReason::StaleInput);
                }
                push_row(
                    &mut out,
                    row.bounds,
                    row.placement,
                    (u32::from(row.cull) * CULL) | kind,
                    [
                        0,
                        0,
                        row.requests.start,
                        row.requests.end - row.requests.start,
                    ],
                );
            }
            for row in &feedback.rows {
                let projection = match row.projection {
                    FeedbackProjection::Geometry {
                        error,
                        prior_refine,
                    } => [error.to_bits(), u32::from(prior_refine), 0, 0, 0, 0, 0, 0],
                    FeedbackProjection::Mip { dimensions, uv } => {
                        let bit = feedback.bits[row.requests.start as usize];
                        let Some(TargetHint::Mip(mip)) = feedback.dictionary.target(bit) else {
                            return Err(ClusterReason::StaleInput);
                        };
                        [
                            dimensions[0],
                            dimensions[1],
                            uv[0].to_bits(),
                            uv[1].to_bits(),
                            mip.source_base,
                            0,
                            0,
                            0,
                        ]
                    }
                };
                push_words(&mut out, projection);
            }
            for &bit in &feedback.bits {
                if bit >= self.keys {
                    return Err(ClusterReason::StaleInput);
                }
                push_words(&mut out, [bit]);
            }
        }
        if out.len() != bytes {
            return Err(ClusterReason::StaleInput);
        }
        Ok(out)
    }
}

fn push_row(out: &mut Vec<u8>, bounds: Aabb, placement: u32, flags: u32, tail: [u32; 4]) {
    push_floats(out, bounds.min.to_array());
    push_words(out, [placement]);
    push_floats(out, bounds.max.to_array());
    push_words(out, [flags]);
    push_words(out, tail);
}

fn push_floats<const N: usize>(out: &mut Vec<u8>, values: [f32; N]) {
    push_words(out, values.map(f32::to_bits));
}

fn push_words<const N: usize>(out: &mut Vec<u8>, values: [u32; N]) {
    for value in values {
        out.extend_from_slice(&value.to_le_bytes());
    }
}

fn as_word(value: usize) -> Result<u32, ClusterReason> {
    u32::try_from(value).map_err(|_| ClusterReason::Limit)
}

fn add(a: u32, b: u32) -> Result<u32, ClusterReason> {
    a.checked_add(b).ok_or(ClusterReason::Limit)
}

fn mul(a: u32, b: u32) -> Result<u32, ClusterReason> {
    a.checked_mul(b).ok_or(ClusterReason::Limit)
}

pub(in crate::renderer) struct Pipeline {
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
}

impl Pipeline {
    pub(in crate::renderer) fn new(device: &wgpu::Device) -> Result<Self, ClusterReason> {
        Self::create(device).map_err(|_| ClusterReason::PipelineUnavailable)
    }

    fn create(device: &wgpu::Device) -> Result<Self, String> {
        let (pipeline, error) = crate::scope::capture(device, || {
            let bindings = [
                wgpu::BufferBindingType::Uniform,
                wgpu::BufferBindingType::Storage { read_only: true },
                wgpu::BufferBindingType::Storage { read_only: false },
                wgpu::BufferBindingType::Storage { read_only: false },
            ];
            let entries = std::array::from_fn::<_, 4, _>(|index| wgpu::BindGroupLayoutEntry {
                binding: index as u32,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: bindings[index],
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            });
            let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("cluster compute bindings"),
                entries: &entries,
            });
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("cluster compute layout"),
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            });
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("cluster culling"),
                source: wgpu::ShaderSource::Wgsl(include_str!("cluster.wgsl").into()),
            });
            let pipeline = device.create_engine_compute(&wgpu::ComputePipelineDescriptor {
                label: Some("cluster culling"),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some("cull"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
            Self { layout, pipeline }
        });
        error.map_or(Ok(pipeline), Err)
    }

    pub(in crate::renderer) fn bind(
        &self,
        device: &wgpu::Device,
        buffers: [&wgpu::Buffer; 4],
    ) -> wgpu::BindGroup {
        let entries = std::array::from_fn::<_, 4, _>(|index| wgpu::BindGroupEntry {
            binding: index as u32,
            resource: buffers[index].as_entire_binding(),
        });
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cluster compute"),
            layout: &self.layout,
            entries: &entries,
        })
    }

    pub(in crate::renderer) fn command(&self, group: wgpu::BindGroup, groups: u32) -> Dispatch {
        Dispatch {
            pipeline: self.pipeline.clone(),
            group,
            groups,
        }
    }
}

pub(in crate::renderer) struct Dispatch {
    pipeline: wgpu::ComputePipeline,
    group: wgpu::BindGroup,
    groups: u32,
}

impl Dispatch {
    pub(in crate::renderer) fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("cluster culling"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.group, &[]);
        pass.dispatch_workgroups(self.groups, 1, 1);
    }
}

#[cfg(test)]
mod tests;
