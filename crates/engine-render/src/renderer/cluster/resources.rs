//! Physical allocations for one checked recording.

use super::gpu::{self, GpuView, Layout};
use super::table::ClusterTable;
use crate::streaming::cluster::ClusterReason;
use crate::streaming::session::{
    ClusterBufferCost, ClusterCost, PendingResource, ResidentLease, ResourceDescriptor,
    SessionError, StreamSession, Usage,
};

pub(in crate::renderer) struct Write {
    pub(in crate::renderer) buffer: wgpu::Buffer,
    pub(in crate::renderer) pending: PendingResource,
    pub(in crate::renderer) bytes: Vec<u8>,
}

pub(in crate::renderer) enum TableBuffer {
    Staged(Box<Write>),
    Resident(ResidentLease),
}

pub(in crate::renderer) struct Resources {
    pub(in crate::renderer) uniform: Write,
    pub(in crate::renderer) input: TableBuffer,
    pub(in crate::renderer) arguments: ResidentLease,
    pub(in crate::renderer) feedback: ResidentLease,
    pub(in crate::renderer) readback: Option<ResidentLease>,
    pub(in crate::renderer) execution: Execution,
    pub(in crate::renderer) compact: Option<super::compact::Resources>,
}

pub(in crate::renderer) struct Staged {
    pub(in crate::renderer) execution: Execution,
    pub(in crate::renderer) input: ResidentLease,
    pub(in crate::renderer) arguments: ResidentLease,
    pub(in crate::renderer) readback: Option<ResidentLease>,
    pub(in crate::renderer) compact: Option<super::compact::Draw>,
}

pub(in crate::renderer) struct Execution {
    dispatch: gpu::Dispatch,
    pub(in crate::renderer) compact: Option<super::compact::Command>,
    feedback: wgpu::Buffer,
    clear_feedback: bool,
    copy: Option<ReadbackCopy>,
    feedback_bytes: u64,
}

struct ReadbackCopy {
    source: wgpu::Buffer,
    target: wgpu::Buffer,
    bytes: u64,
}

impl Execution {
    pub(super) fn encode_compute(&self, encoder: &mut wgpu::CommandEncoder) {
        if self.clear_feedback {
            encoder.clear_buffer(&self.feedback, 0, Some(self.feedback_bytes));
        }
        self.dispatch.encode(encoder);
        if let Some(compact) = &self.compact {
            compact.encode(encoder);
        }
    }

    pub(super) fn encode_copy(&self, encoder: &mut wgpu::CommandEncoder) -> bool {
        if let Some(copy) = &self.copy {
            encoder.copy_buffer_to_buffer(&copy.source, 0, &copy.target, 0, copy.bytes);
            true
        } else {
            false
        }
    }
}

pub(super) struct AllocationInput<'a> {
    pub(super) table: &'a ClusterTable,
    pub(super) view: GpuView,
    pub(super) layout: Layout,
    pub(super) pipeline: &'a gpu::Pipeline,
    pub(super) cached: Option<&'a ResidentLease>,
    pub(super) diagnostic: bool,
}

pub(super) fn allocate(
    device: &wgpu::Device,
    session: &mut StreamSession,
    generation: u64,
    input: AllocationInput<'_>,
) -> Result<Resources, ClusterReason> {
    let AllocationInput {
        table,
        view,
        layout,
        pipeline,
        cached,
        diagnostic,
    } = input;
    use wgpu::BufferUsages as Gpu;

    let sampled = layout.keys > 0;
    debug_assert!(!sampled || !diagnostic);
    let argument_usage = Usage::STORAGE | Usage::INDIRECT;
    let argument_gpu = Gpu::STORAGE | Gpu::INDIRECT;
    let argument_usage = if diagnostic {
        argument_usage | Usage::COPY_SRC
    } else {
        argument_usage
    };
    let argument_gpu = if diagnostic {
        argument_gpu | Gpu::COPY_SRC
    } else {
        argument_gpu
    };
    let uniform_size = gpu::PARAM_BYTES;
    let table_size = layout.table_bytes();
    let arg_size = layout.argument_bytes();
    let feedback_size = layout.feedback_bytes();
    let copy_bytes = if diagnostic { arg_size } else { feedback_size };
    let feedback_usage = if sampled {
        Usage::STORAGE | Usage::COPY_DST | Usage::COPY_SRC
    } else {
        Usage::STORAGE
    };
    let feedback_gpu = if sampled {
        Gpu::STORAGE | Gpu::COPY_DST | Gpu::COPY_SRC
    } else {
        Gpu::STORAGE
    };
    let specifications = [
        Some((
            uniform_size,
            Usage::COPY_DST | Usage::UNIFORM,
            Gpu::COPY_DST | Gpu::UNIFORM,
            true,
            0,
        )),
        cached.is_none().then_some((
            table_size,
            Usage::COPY_DST | Usage::STORAGE,
            Gpu::COPY_DST | Gpu::STORAGE,
            true,
            std::mem::size_of::<Write>() as u64,
        )),
        Some((arg_size, argument_usage, argument_gpu, false, 0)),
        Some((feedback_size, feedback_usage, feedback_gpu, false, 0)),
        (sampled || diagnostic).then_some((
            copy_bytes,
            Usage::COPY_DST,
            Gpu::MAP_READ | Gpu::COPY_DST,
            false,
            if diagnostic {
                copy_bytes * 2
            } else {
                copy_bytes
            },
        )),
    ];
    let buffers = specifications.map(|spec| {
        spec.map(|(size, usage, _, staged, cpu)| ClusterBufferCost {
            descriptor: ResourceDescriptor::buffer(size, usage),
            staging: if staged { size } else { 0 },
            cpu,
        })
    });
    let [
        Some(uniform_cost),
        table_cost,
        Some(args_cost),
        Some(report_cost),
        map_cost,
    ] = session
        .reserve_cluster(generation, ClusterCost { buffers })
        .map_err(allocation_reason)?
        .buffers
    else {
        return Err(ClusterReason::Budget);
    };
    let params = layout.params(view);
    let packed = if cached.is_none() {
        Some(layout.pack(table)?)
    } else {
        None
    };
    let cached_buffer = cached.and_then(|lease| lease.downcast_resource::<wgpu::Buffer>());
    let create = |index: usize, label| {
        specifications[index].map(|(size, _, usage, _, _)| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        })
    };
    let (created, error) = crate::scope::capture(device, || {
        let (Some(uniform), Some(table), Some(args), Some(report)) = (
            create(0, "cluster parameters"),
            cached_buffer
                .cloned()
                .or_else(|| create(1, "cluster slot table")),
            create(2, "cluster indexed arguments"),
            create(3, "cluster feedback words"),
        ) else {
            return None;
        };
        let readback = create(4, "cluster feedback readback");
        let group = pipeline.bind(device, [&uniform, &table, &args, &report]);
        Some((uniform, table, args, report, readback, group))
    });
    let Some((uniform, input, args, report, readback, group)) = created.filter(|_| error.is_none())
    else {
        return Err(ClusterReason::Budget);
    };
    let readback_lease = match (map_cost, &readback) {
        (Some(cost), Some(buffer)) => Some(
            cost.retain_unstaged(buffer.clone())
                .map_err(allocation_reason)?,
        ),
        (None, None) => None,
        _ => return Err(ClusterReason::Budget),
    };
    let input = match (table_cost, packed, cached) {
        (Some(pending), Some(bytes), None) => TableBuffer::Staged(Box::new(Write {
            buffer: input,
            pending,
            bytes,
        })),
        (None, None, Some(lease)) => TableBuffer::Resident(lease.clone()),
        _ => return Err(ClusterReason::StaleInput),
    };
    let copy = readback.map(|target| ReadbackCopy {
        source: if diagnostic {
            args.clone()
        } else {
            report.clone()
        },
        target,
        bytes: copy_bytes,
    });
    Ok(Resources {
        uniform: Write {
            buffer: uniform,
            pending: uniform_cost,
            bytes: params,
        },
        input,
        arguments: args_cost.retain_unstaged(args).map_err(allocation_reason)?,
        feedback: report_cost
            .retain_unstaged(report.clone())
            .map_err(allocation_reason)?,
        readback: readback_lease,
        compact: None,
        execution: Execution {
            dispatch: pipeline.command(group, layout.groups()),
            compact: None,
            feedback: report,
            clear_feedback: sampled,
            copy,
            feedback_bytes: feedback_size,
        },
    })
}

fn allocation_reason(error: SessionError) -> ClusterReason {
    match error {
        SessionError::WrongDevice => ClusterReason::WrongDevice,
        SessionError::TooLarge | SessionError::InvalidResource => ClusterReason::Limit,
        _ => ClusterReason::Budget,
    }
}
