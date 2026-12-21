//! Stable range compaction for the opt-in R9 forward path.

use crate::renderer::precache::metrics::PipelineDevice;

use std::num::NonZeroU64;
use std::ops::Range;

use super::gpu::ARG_BYTES;
use super::resources::Write;
use super::table::{ClusterTable, TablePage, TableRun};
use crate::streaming::cluster::ClusterReason;
use crate::streaming::geometry::ResidentCut;
use crate::streaming::session::{
    ClusterBufferCost, ClusterCost, GeometryCandidate, ResidentLease, ResourceDescriptor,
    StreamSession, TableCharge, Usage,
};

const LANES: u32 = 64;
const HEADER_WORDS: u64 = 7;
const CONFIG_BYTES: u64 = (HEADER_WORDS + LANES as u64) * 4;
pub(super) const CALLS_PER_GROUP: u32 = 2;

pub(super) struct Pipeline {
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
}

impl Pipeline {
    pub(super) fn new(device: &wgpu::Device) -> Result<Self, ClusterReason> {
        let (pipeline, error) = crate::scope::capture(device, || {
            let entries = std::array::from_fn::<_, 4, _>(|binding| wgpu::BindGroupLayoutEntry {
                binding: binding as u32,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage {
                        read_only: binding < 3,
                    },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            });
            let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("cluster compact bindings"),
                entries: &entries,
            });
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("cluster compact layout"),
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            });
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("cluster compact"),
                source: wgpu::ShaderSource::Wgsl(include_str!("compact.wgsl").into()),
            });
            let pipeline = device.create_engine_compute(&wgpu::ComputePipelineDescriptor {
                label: Some("cluster compact"),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some("compact"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
            Self { pipeline, layout }
        });
        error.map_or(Ok(pipeline), |_| Err(ClusterReason::PipelineUnavailable))
    }
}

pub(super) struct Group {
    pub(super) runs: Range<usize>,
    slots: Range<u32>,
    source: usize,
    source_end: u32,
    output: Range<u32>,
    config_offset: u64,
}

struct SlabDispatch {
    source: usize,
    offset: u64,
    groups: u32,
}

pub(in crate::renderer) struct Plan {
    pub(super) groups: Vec<Group>,
    dispatches: Vec<SlabDispatch>,
    pub(in crate::renderer) sources: Vec<Option<GeometryCandidate>>,
    pub(super) legacy_calls: u32,
    pub(super) index_words: u32,
    pub(in crate::renderer) config_bytes: u64,
    pub(super) cpu_bytes: u64,
    _charge: TableCharge,
}

struct Span {
    first: u32,
    end: u32,
}

impl Plan {
    pub(super) fn new(
        table: &ClusterTable,
        cut: &ResidentCut,
        session: &StreamSession,
        generation: u64,
        limits: &wgpu::Limits,
        byte_ceiling: u64,
    ) -> Result<Self, ClusterReason> {
        if limits.max_storage_buffers_per_shader_stage < 4
            || limits.max_bindings_per_bind_group < 4
            || limits.max_compute_workgroup_storage_size < (LANES * 2 + 2) * 4
            || limits.max_compute_workgroups_per_dimension == 0
        {
            return Err(ClusterReason::UnsupportedDevice);
        }
        let cpu_bytes = (table.runs.len()
            * (size_of::<Group>() + size_of::<SlabDispatch>() + size_of::<Binding>()))
            as u64
            + (table.pages.len() * size_of::<Option<GeometryCandidate>>()) as u64;
        if cpu_bytes > byte_ceiling {
            return Err(ClusterReason::Limit);
        }
        let charge = session
            .reserve_cluster_table(generation, cpu_bytes)
            .map_err(|_| ClusterReason::Budget)?;
        let mut plan = Self {
            groups: reserved(table.runs.len())?,
            dispatches: reserved(table.runs.len())?,
            sources: reserved(table.pages.len())?,
            legacy_calls: table.slots.len() as u32,
            index_words: 0,
            config_bytes: 0,
            cpu_bytes,
            _charge: charge,
        };
        plan.sources.resize_with(table.pages.len(), || None);
        let alignment = u64::from(limits.min_storage_buffer_offset_alignment.max(4));
        let mut run_index = 0;
        while let Some(run) = table.runs.get(run_index) {
            let start = run_index;
            run_index += 1;
            let Some((candidate, span)) = source(cut, table, run) else {
                continue;
            };
            let mut group = Group {
                runs: start..run_index,
                slots: run.slots.clone(),
                source: run.page as usize,
                source_end: span.end,
                output: plan.index_words..plan.index_words,
                config_offset: 0,
            };
            let mut source_pages = [None; LANES as usize];
            source_pages[0] = Some((run.page, candidate));
            let mut source_count = 1;
            while let Some(next) = table.runs.get(run_index) {
                if next.placement != run.placement
                    || next.slots.start != group.slots.end
                    || next.slots.end - group.slots.start > LANES
                {
                    break;
                }
                let Some((next_candidate, next_span)) = source(cut, table, next) else {
                    break;
                };
                if !same_slab(candidate, next_candidate) || next_span.first != group.source_end {
                    break;
                }
                group.source_end = next_span.end;
                group.slots.end = next.slots.end;
                source_pages[source_count] = Some((next.page, next_candidate));
                source_count += 1;
                run_index += 1;
            }
            let slots = group.slots.end - group.slots.start;
            if slots <= CALLS_PER_GROUP {
                continue;
            }
            for (page, candidate) in source_pages.into_iter().take(source_count).flatten() {
                let stored = &mut plan.sources[page as usize];
                if stored.is_none() {
                    *stored = Some(candidate.clone());
                }
            }
            group.runs.end = run_index;
            group.output.end = plan
                .index_words
                .checked_add(group.source_end - span.first)
                .ok_or(ClusterReason::Limit)?;
            plan.index_words = group.output.end;
            let continues = plan.dispatches.last().is_some_and(|prior| {
                prior.groups < limits.max_compute_workgroups_per_dimension
                    && plan.sources[prior.source]
                        .as_ref()
                        .is_some_and(|previous| same_slab(previous, candidate))
            });
            if continues {
                let prior = plan
                    .dispatches
                    .last_mut()
                    .ok_or(ClusterReason::StaleInput)?;
                prior.groups += 1;
                group.config_offset = plan.config_bytes;
            } else {
                group.config_offset = plan.config_bytes.div_ceil(alignment) * alignment;
                plan.dispatches.push(SlabDispatch {
                    source: group.source,
                    offset: group.config_offset,
                    groups: 1,
                });
            }
            plan.config_bytes = group.config_offset + CONFIG_BYTES;
            plan.legacy_calls -= slots;
            plan.groups.push(group);
        }
        let storage_max = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        if plan.groups.is_empty() {
            return Err(ClusterReason::NoEligibleBatches);
        }
        if plan.total_bytes() > byte_ceiling
            || [
                plan.config_bytes,
                plan.argument_bytes() + plan.index_bytes(),
            ]
            .into_iter()
            .any(|bytes| bytes > storage_max)
        {
            return Err(ClusterReason::Limit);
        }
        Ok(plan)
    }

    pub(super) fn dispatch_count(&self) -> u32 {
        self.dispatches.len() as u32
    }

    pub(super) fn argument_bytes(&self) -> u64 {
        self.groups.len() as u64 * ARG_BYTES * u64::from(CALLS_PER_GROUP)
    }

    pub(super) fn index_bytes(&self) -> u64 {
        u64::from(self.index_words) * 4
    }

    pub(super) fn scratch_bytes(&self) -> u64 {
        self.argument_bytes() + self.index_bytes()
    }

    pub(super) fn total_bytes(&self) -> u64 {
        self.cpu_bytes + self.config_bytes * 2 + self.argument_bytes() + self.index_bytes()
    }

    pub(in crate::renderer) fn additional_uses(&self) -> usize {
        // Config upload, three compute buffer uses, two draw reads and each
        // distinct source page read. The legacy footprint is kept as headroom.
        6 + self.sources.iter().flatten().count()
    }

    fn pack(&self, table: &ClusterTable) -> Result<Vec<u8>, ClusterReason> {
        let size = usize::try_from(self.config_bytes).map_err(|_| ClusterReason::Limit)?;
        let mut bytes = reserved(size)?;
        for (argument, group) in self.groups.iter().enumerate() {
            bytes.resize(group.config_offset as usize, 0);
            let source = self.sources[group.source]
                .as_ref()
                .and_then(GeometryCandidate::gpu_binding)
                .ok_or(ClusterReason::StaleInput)?;
            let vertex_words =
                u32::try_from(source.slab_vertex_end / 4).map_err(|_| ClusterReason::Limit)?;
            let header = [
                group.slots.start,
                group.slots.end - group.slots.start,
                group.output.start,
                group.output.end - group.output.start,
                argument as u32,
                (self.argument_bytes() / 4) as u32,
                vertex_words,
            ];
            for word in header {
                bytes.extend_from_slice(&word.to_le_bytes());
            }
            for run in &table.runs[group.runs.clone()] {
                let candidate = self.sources[run.page as usize]
                    .as_ref()
                    .ok_or(ClusterReason::StaleInput)?;
                let binding = candidate.gpu_binding().ok_or(ClusterReason::StaleInput)?;
                let first = u32::try_from(binding.page_indices.start / 4)
                    .map_err(|_| ClusterReason::Limit)?;
                for _ in run.slots.clone() {
                    bytes.extend_from_slice(&first.to_le_bytes());
                }
            }
            bytes.resize((group.config_offset + CONFIG_BYTES) as usize, 0);
        }
        if bytes.len() != size {
            return Err(ClusterReason::StaleInput);
        }
        Ok(bytes)
    }
}

fn reserved<T>(count: usize) -> Result<Vec<T>, ClusterReason> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| ClusterReason::Budget)?;
    if values.capacity() != count {
        return Err(ClusterReason::Budget);
    }
    Ok(values)
}

fn source<'a>(
    cut: &'a ResidentCut,
    table: &ClusterTable,
    run: &TableRun,
) -> Option<(&'a GeometryCandidate, Span)> {
    if run.slots.is_empty() || run.slots.end - run.slots.start > LANES {
        return None;
    }
    let page = table.pages.get(run.page as usize)?;
    let candidate = resolve_page(cut, page)?;
    let binding = candidate.gpu_binding()?;
    if binding.slab.is_none() || !binding.buffer.usage().contains(wgpu::BufferUsages::STORAGE) {
        return None;
    }
    let span = Span {
        first: u32::try_from(binding.page_indices.start / 4).ok()?,
        end: u32::try_from(binding.page_indices.end / 4).ok()?,
    };
    (span.end - span.first == page.range.index_count).then_some((candidate, span))
}

fn resolve_page<'a>(cut: &'a ResidentCut, page: &TablePage) -> Option<&'a GeometryCandidate> {
    let (first, pages) = cut.draw_pages(page.mesh)?;
    let physical = pages.get((page.cut_page as usize).checked_sub(first)?)?;
    let candidate = &physical.candidate;
    let intent = candidate.intent();
    (intent.current()
        && candidate.lease().id() == page.allocation
        && intent.key() == page.key
        && intent.epoch() == page.intent_epoch
        && intent.target().binding_epoch == page.binding
        && intent.target().logical_revision == page.revision)
        .then_some(candidate)
}

fn same_slab(left: &GeometryCandidate, right: &GeometryCandidate) -> bool {
    match (left.slab(), right.slab()) {
        (Some(left), Some(right)) => std::sync::Arc::ptr_eq(left, right),
        _ => false,
    }
}

pub(in crate::renderer) struct Draw {
    pub(super) plan: Plan,
    pub(in crate::renderer) scratch: ResidentLease,
}

impl Draw {
    pub(in crate::renderer) fn sources(&self) -> impl Iterator<Item = &GeometryCandidate> {
        self.plan.sources.iter().flatten()
    }

    pub(in crate::renderer) fn argument_bytes(&self) -> u64 {
        self.plan.argument_bytes()
    }

    pub(in crate::renderer) fn uses_legacy_arguments(&self) -> bool {
        self.plan.legacy_calls != 0
    }
}

pub(in crate::renderer) struct Resources {
    pub(in crate::renderer) config: Write,
    pub(in crate::renderer) draw: Draw,
    pub(in crate::renderer) command: Command,
}

pub(in crate::renderer) struct Command {
    pipeline: wgpu::ComputePipeline,
    bindings: Vec<Binding>,
}

struct Binding {
    group: wgpu::BindGroup,
    count: u32,
}

impl Command {
    pub(super) fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("cluster compact"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        for binding in &self.bindings {
            pass.set_bind_group(0, &binding.group, &[]);
            pass.dispatch_workgroups(binding.count, 1, 1);
        }
    }
}

pub(super) struct AllocationInput<'a> {
    pub(super) table: &'a ClusterTable,
    pub(super) frozen: &'a ResidentLease,
    pub(super) plan: Plan,
    pub(super) cached_scratch: Option<&'a ResidentLease>,
}

pub(super) fn allocate(
    device: &wgpu::Device,
    session: &mut StreamSession,
    generation: u64,
    pipeline: &Pipeline,
    input: AllocationInput<'_>,
) -> Result<Resources, ClusterReason> {
    let AllocationInput {
        table,
        frozen,
        plan,
        cached_scratch,
    } = input;
    let frozen = frozen
        .downcast_resource::<wgpu::Buffer>()
        .ok_or(ClusterReason::StaleInput)?;
    let mut bindings = reserved(plan.dispatches.len())?;
    let config = Some(ClusterBufferCost {
        descriptor: ResourceDescriptor::buffer(plan.config_bytes, Usage::STORAGE | Usage::COPY_DST),
        staging: plan.config_bytes,
        cpu: 0,
    });
    let scratch = cached_scratch.is_none().then_some(ClusterBufferCost {
        descriptor: ResourceDescriptor::buffer(
            plan.scratch_bytes(),
            Usage::STORAGE | Usage::INDIRECT | Usage::INDEX,
        ),
        staging: 0,
        cpu: 0,
    });
    let [Some(config_cost), scratch_cost, None, None, None] = session
        .reserve_cluster(
            generation,
            ClusterCost {
                buffers: [config, scratch, None, None, None],
            },
        )
        .map_err(|_| ClusterReason::Budget)?
        .buffers
    else {
        return Err(ClusterReason::Budget);
    };
    let cached_buffer = cached_scratch
        .map(|lease| {
            lease
                .downcast_resource::<wgpu::Buffer>()
                .ok_or(ClusterReason::StaleInput)
        })
        .transpose()?;
    let bytes = plan.pack(table)?;
    let (allocated, error) = crate::scope::capture(device, || {
        use wgpu::BufferUsages as Gpu;
        let make = |size, label, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: Gpu::STORAGE | usage,
                mapped_at_creation: false,
            })
        };
        let config = make(plan.config_bytes, "cluster compact ranges", Gpu::COPY_DST);
        let scratch = cached_buffer.cloned().unwrap_or_else(|| {
            make(
                plan.scratch_bytes(),
                "cluster compact output",
                Gpu::INDIRECT | Gpu::INDEX,
            )
        });
        for dispatch in &plan.dispatches {
            let source = plan.sources[dispatch.source]
                .as_ref()
                .and_then(GeometryCandidate::gpu_binding)
                .ok_or(ClusterReason::StaleInput)?;
            let buffers = [
                frozen.as_entire_binding(),
                source.buffer.as_entire_binding(),
                wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &config,
                    offset: dispatch.offset,
                    size: NonZeroU64::new(u64::from(dispatch.groups) * CONFIG_BYTES),
                }),
                scratch.as_entire_binding(),
            ];
            let entries = std::array::from_fn::<_, 4, _>(|binding| wgpu::BindGroupEntry {
                binding: binding as u32,
                resource: buffers[binding].clone(),
            });
            bindings.push(Binding {
                group: device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("cluster compact slab"),
                    layout: &pipeline.layout,
                    entries: &entries,
                }),
                count: dispatch.groups,
            });
        }
        Ok((config, scratch))
    });
    if error.is_some() {
        return Err(ClusterReason::PipelineUnavailable);
    }
    let (config, scratch) = allocated?;
    let scratch = match (cached_scratch, scratch_cost) {
        (Some(lease), None) => lease.clone(),
        (None, Some(cost)) => cost
            .retain_unstaged(scratch)
            .map_err(|_| ClusterReason::Budget)?,
        _ => return Err(ClusterReason::StaleInput),
    };
    Ok(Resources {
        config: Write {
            buffer: config,
            pending: config_cost,
            bytes,
        },
        draw: Draw { plan, scratch },
        command: Command {
            pipeline: pipeline.pipeline.clone(),
            bindings,
        },
    })
}

#[cfg(test)]
mod tests;
