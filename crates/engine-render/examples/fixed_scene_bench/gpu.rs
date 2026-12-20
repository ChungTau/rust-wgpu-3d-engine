//! Resolve distinct timestamp pairs after the last timed frame has completed.

use engine_render::{GpuContext, Renderer, wgpu};

use crate::{BenchResult, GPU_DEADLINE};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct OcclusionCounts {
    pub(crate) tested: u32,
    pub(crate) first: u32,
    pub(crate) second: u32,
    pub(crate) main: u32,
}

impl OcclusionCounts {
    pub(crate) fn request(device: &wgpu::Device, renderer: &mut Renderer) -> wgpu::Buffer {
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fixed-scene occlusion diagnostics"),
            size: 16,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        renderer.write_occlusion_culling_counts(&buffer, 0);
        buffer
    }

    pub(crate) fn read(device: &wgpu::Device, buffer: wgpu::Buffer) -> BenchResult<Self> {
        let (send, recv) = std::sync::mpsc::channel();
        buffer.map_async(wgpu::MapMode::Read, .., move |result| {
            let _ = send.send(result);
        });
        device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: Some(GPU_DEADLINE),
        })?;
        recv.try_recv()??;
        let mapped = buffer.slice(..).get_mapped_range()?;
        let word = |index: usize| u32::from_le_bytes(mapped[index * 4..][..4].try_into().unwrap());
        Ok(Self {
            tested: word(0),
            first: word(1),
            second: word(2),
            main: word(3),
        })
    }

    pub(crate) fn valid(self, expected: u32) -> bool {
        self.tested != 0
            && self.tested == expected
            && u64::from(self.first) + u64::from(self.second) <= u64::from(self.tested)
            && u64::from(self.main) <= u64::from(self.first) + u64::from(self.second)
    }
}

pub(crate) struct MainPassQueries {
    queries: wgpu::QuerySet,
    pairs: u32,
}

impl MainPassQueries {
    pub(crate) fn new(device: &wgpu::Device, pairs: u32) -> Self {
        let queries = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("fixed-scene main pass timestamps"),
            ty: wgpu::QueryType::Timestamp,
            count: pairs * 2,
        });
        Self { queries, pairs }
    }

    pub(crate) fn record(&self, renderer: &mut Renderer, frame: u32) -> BenchResult<()> {
        if !renderer.write_main_pass_timestamps(&self.queries, frame * 2) {
            return Err("renderer refused main-pass timestamps".into());
        }
        Ok(())
    }

    pub(crate) fn read(self, context: &GpuContext) -> BenchResult<Vec<u64>> {
        let device = context.device();
        let queue = context.queue();
        let bytes = u64::from(self.pairs) * 16;
        let buffer = |usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("fixed-scene timestamp buffer"),
                size: bytes,
                usage,
                mapped_at_creation: false,
            })
        };
        let resolved = buffer(wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC);
        let readback = buffer(wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ);
        let mut encoder = device.create_command_encoder(&Default::default());
        // Metal requires the render work to complete before resolving its pass-end timestamps.
        encoder.resolve_query_set(&self.queries, 0..self.pairs * 2, &resolved, 0);
        encoder.copy_buffer_to_buffer(&resolved, 0, &readback, 0, bytes);
        let submission = queue
            .submit([encoder.finish()])
            .ok_or("query submit failed")?;
        let (send, recv) = std::sync::mpsc::channel();
        readback.map_async(wgpu::MapMode::Read, .., move |result| {
            let _ = send.send(result);
        });
        device.poll(wgpu::PollType::Wait {
            submission_index: Some(submission),
            timeout: Some(GPU_DEADLINE),
        })?;
        recv.try_recv()??;

        let period = f64::from(queue.get_timestamp_period());
        let mut previous_end = 0;
        readback
            .slice(..)
            .get_mapped_range()?
            .as_chunks::<16>()
            .0
            .iter()
            .enumerate()
            .map(|(frame, pair)| {
                let start = u64::from_le_bytes(pair[..8].try_into()?);
                let end = u64::from_le_bytes(pair[8..].try_into()?);
                if start == 0 || end <= start || start < previous_end {
                    return Err(
                        format!("invalid GPU timestamp pair at measured frame {frame}").into(),
                    );
                }
                previous_end = end;
                Ok(((end - start) as f64 * period).round() as u64)
            })
            .collect()
    }
}
