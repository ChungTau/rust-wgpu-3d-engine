#![cfg(test)]

//! Test-only observation of the charged argument copy from an accepted frame.

use std::cell::RefCell;
use std::sync::mpsc::{self, Receiver};
use std::time::Duration;

use crate::renderer::cluster::ClusterArgumentTicket;
use crate::streaming::cluster::FrameStamp;

struct Mapping {
    ticket: ClusterArgumentTicket,
    bytes: u64,
    mapped: Receiver<Result<(), wgpu::BufferAsyncError>>,
}

thread_local! { static CAPTURE: RefCell<Option<Mapping>> = const { RefCell::new(None) }; }

pub(crate) fn observe(ticket: ClusterArgumentTicket) {
    let allocation = ticket.readback.id();
    assert_eq!(allocation.owner, ticket.stamp.frame.owner);
    assert_eq!(
        allocation.device_generation,
        ticket.stamp.frame.device_generation
    );
    let buffer = ticket.readback.downcast_resource::<wgpu::Buffer>().unwrap();
    let bytes = (ticket.expected.len() * 20) as u64;
    assert!(bytes > 0 && bytes <= buffer.size() && bytes <= ticket.readback.bytes());
    let (send, mapped) = mpsc::sync_channel(1);
    super::super::map_cluster_readback(buffer, bytes, move |result| {
        let _ = send.send(result);
    });
    assert!(
        CAPTURE
            .replace(Some(Mapping {
                ticket,
                bytes,
                mapped
            }))
            .is_none()
    );
}

pub(super) fn take(device: &wgpu::Device) -> (FrameStamp, Vec<[u32; 5]>, Vec<[u32; 5]>) {
    let capture = CAPTURE
        .take()
        .expect("no argument copy from a successfully accepted submission");
    device
        .poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: Some(Duration::from_secs(8)),
        })
        .unwrap();
    capture.mapped.try_recv().unwrap().unwrap();
    let buffer = capture
        .ticket
        .readback
        .downcast_resource::<wgpu::Buffer>()
        .unwrap();
    let mapped = buffer.slice(..capture.bytes).get_mapped_range().unwrap();
    let (records, tail) = mapped.as_chunks::<20>();
    assert!(tail.is_empty());
    let actual = records
        .iter()
        .map(|record| {
            let words = record.as_chunks::<4>().0;
            std::array::from_fn(|i| u32::from_le_bytes(words[i]))
        })
        .collect();
    drop(mapped);
    buffer.unmap();
    (capture.ticket.stamp, actual, capture.ticket.expected)
}
