#![cfg(test)]

//! Desktop observations from the exact published recording.

use std::cell::RefCell;
use std::sync::mpsc::{self, Receiver};
use std::time::Duration;

use crate::streaming::session::{ResidentLease, Usage};
use crate::visibility::{FramePlan, FrameProductKind};

const WAIT: Duration = Duration::from_secs(8);

struct Mapping {
    plan: FramePlan,
    lease: ResidentLease,
    mapped: Receiver<Result<(), wgpu::BufferAsyncError>>,
    bytes: usize,
}

thread_local! { static CAPTURE: RefCell<Option<Mapping>> = const { RefCell::new(None) }; }

fn padded_row(width: usize, texel: usize) -> usize {
    let alignment = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as usize;
    width.checked_mul(texel).unwrap().div_ceil(alignment) * alignment
}

pub(super) fn observe(plan: FramePlan, lease: ResidentLease) {
    assert_eq!(lease.id().owner, plan.frame.owner);
    assert_eq!(lease.id().device_generation, plan.frame.device_generation);
    assert!(lease.descriptor().usages.contains(Usage::COPY_DST));
    let copies = [
        (
            FrameProductKind::Id,
            wgpu::TextureFormat::Rg32Uint,
            wgpu::TextureAspect::All,
        ),
        (
            FrameProductKind::Depth,
            wgpu::TextureFormat::Depth32Float,
            wgpu::TextureAspect::DepthOnly,
        ),
    ];
    for (kind, format, aspect) in copies {
        let product = plan.product(kind).expect("missing accepted product");
        assert_eq!(
            (product.frame, product.attempt, product.version),
            (plan.frame, plan.attempt, plan.output_id)
        );
        assert_eq!(
            (product.extent, product.content, product.samples),
            (plan.allocation, plan.content, 1)
        );
        assert_eq!((product.format, product.aspect), (format, aspect));
        assert!(product.usage.contains(wgpu::TextureUsages::COPY_SRC));
        let allocation = product.allocation.expect("mapped product must be leased");
        assert_eq!(allocation.owner, plan.frame.owner);
        assert_eq!(allocation.device_generation, plan.frame.device_generation);
        assert_ne!(allocation, lease.id());
    }
    let [width, height] = plan.allocation.map(|side| side as usize);
    let bytes = (padded_row(width, 8) + padded_row(width, 4))
        .checked_mul(height)
        .unwrap();
    let buffer = lease.downcast_resource::<wgpu::Buffer>().unwrap();
    assert_eq!(
        buffer.usage(),
        wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ
    );
    assert!(bytes > 0 && bytes as u64 == lease.bytes() && bytes as u64 == buffer.size());
    let (send, mapped) = mpsc::sync_channel(1);
    super::map_cluster_readback(buffer, bytes as u64, move |result| {
        let _ = send.send(result);
    });
    assert!(
        CAPTURE
            .replace(Some(Mapping {
                plan,
                lease,
                mapped,
                bytes
            }))
            .is_none()
    );
}

struct Raster {
    plan: FramePlan,
    ids: Vec<[u32; 2]>,
    depth: Vec<f32>,
}

fn take(device: &wgpu::Device) -> Raster {
    let mapping = CAPTURE
        .take()
        .expect("no diagnostic from accepted visibility frame");
    device
        .poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: Some(WAIT),
        })
        .unwrap();
    mapping.mapped.try_recv().unwrap().unwrap();
    let buffer = mapping.lease.downcast_resource::<wgpu::Buffer>().unwrap();
    let data = buffer
        .slice(..mapping.bytes as u64)
        .get_mapped_range()
        .unwrap();
    let [width, height] = mapping.plan.allocation.map(|side| side as usize);
    let id_row = padded_row(width, 8);
    let depth_row = padded_row(width, 4);
    let (id_data, depth_data) = data.split_at(height * id_row);
    let ids = id_data
        .chunks_exact(id_row)
        .flat_map(|row| {
            row[..width * 8].as_chunks::<8>().0.iter().map(|pair| {
                let (draw, primitive) = pair.split_at(4);
                [
                    u32::from_le_bytes(draw.try_into().unwrap()),
                    u32::from_le_bytes(primitive.try_into().unwrap()),
                ]
            })
        })
        .collect();
    let depth = depth_data
        .chunks_exact(depth_row)
        .flat_map(|row| {
            row[..width * 4]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|pixel| f32::from_le_bytes(*pixel))
        })
        .collect();
    drop(data);
    buffer.unmap();
    Raster {
        plan: mapping.plan,
        ids,
        depth,
    }
}

mod tests;
