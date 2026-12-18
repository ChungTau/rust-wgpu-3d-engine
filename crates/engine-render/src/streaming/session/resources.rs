use std::any::Any;
use std::fmt;
use std::ops::BitOr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use crate::streaming::{Cost, Key, ResourceKey, SourceId};

use super::{DualReservation, FrameUses, SessionError, StagingHold, StreamSession};

/// Unique renderer identity for its entire lifetime, including device replacement.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct OwnerId(u64);

impl OwnerId {
    pub(super) fn next(next: &AtomicU64) -> Result<Self, SessionError> {
        let serial = next
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |value| {
                value.checked_add(1)
            })
            .map_err(|_| SessionError::IdentityExhausted)?;
        Ok(Self(serial))
    }
}

/// Address of a physical allocation. Content identity is separate and may be reused.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct AllocationId {
    /// Renderer that allocated the physical resource.
    pub owner: OwnerId,
    /// Effective generation of the allocating device.
    pub device_generation: u64,
    /// Monotonic serial within the owner, across device generations.
    pub serial: u64,
}

/// Texture aspects tracked as independent subresources.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AspectMask(u8);

impl AspectMask {
    /// Color plane.
    pub const COLOR: Self = Self(1);
    /// Depth plane.
    pub const DEPTH: Self = Self(2);
    /// Stencil plane.
    pub const STENCIL: Self = Self(4);

    fn contains(self, other: Self) -> bool {
        other.0 != 0 && self.0 & other.0 == other.0
    }

    fn overlaps(self, other: Self) -> bool {
        self.0 & other.0 != 0
    }

    fn valid(self) -> bool {
        self.0 != 0 && (!self.overlaps(Self::COLOR) || self == Self::COLOR)
    }
}

impl BitOr for AspectMask {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

/// Declared device usages. Allocation descriptors accept unions, individual accesses use one bit.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Usage(u16);

impl Usage {
    /// Copy or readback source.
    pub const COPY_SRC: Self = Self(1 << 0);
    /// Copy, staging or readback destination.
    pub const COPY_DST: Self = Self(1 << 1);
    /// Read or write shader storage.
    pub const STORAGE: Self = Self(1 << 2);
    /// Sampled texture.
    pub const SAMPLED: Self = Self(1 << 3);
    /// Color, depth or stencil attachment.
    pub const ATTACHMENT: Self = Self(1 << 4);
    /// Vertex fetch buffer.
    pub const VERTEX: Self = Self(1 << 5);
    /// Index fetch buffer.
    pub const INDEX: Self = Self(1 << 6);
    /// Indirect argument buffer.
    pub const INDIRECT: Self = Self(1 << 7);
    /// Uniform buffer.
    pub const UNIFORM: Self = Self(1 << 8);
    /// A final presentable resource read.
    pub const PRESENT: Self = Self(1 << 9);

    fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }

    fn accepts(self, access: Access) -> bool {
        match self {
            Self::COPY_DST => access == Access::Write,
            Self::STORAGE | Self::ATTACHMENT => true,
            _ => self.0.count_ones() == 1 && access == Access::Read,
        }
    }
}

impl BitOr for Usage {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

/// Physical shape used for range validation across backends.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum ResourceShape {
    /// Byte-addressed allocation.
    Buffer {
        /// Actual accessible size.
        size: u64,
    },
    /// Texture with independently addressable mips, layers and aspects.
    Texture {
        /// Allocated mip count.
        mips: u32,
        /// Allocated layer count.
        layers: u32,
        /// Allocated aspects.
        aspects: AspectMask,
    },
}

/// Allocation description supplied by a backend before allocating the resource.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ResourceDescriptor {
    /// Allocated shape.
    pub shape: ResourceShape,
    /// Logical physical GPU bytes charged for this allocation.
    pub gpu_bytes: u64,
    /// Uses allowed by the allocation's backend configuration.
    pub usages: Usage,
}

impl ResourceDescriptor {
    /// Description of a buffer with exactly the supplied allocation size.
    pub fn buffer(size: u64, usages: Usage) -> Self {
        Self {
            shape: ResourceShape::Buffer { size },
            gpu_bytes: size,
            usages,
        }
    }

    fn valid(self) -> bool {
        if self.gpu_bytes == 0 || self.usages.0 == 0 {
            return false;
        }
        match self.shape {
            ResourceShape::Buffer { size } => {
                size > 0
                    && self.gpu_bytes >= size
                    && self.usages.0 & (Usage::SAMPLED | Usage::ATTACHMENT | Usage::PRESENT).0 == 0
            }
            ResourceShape::Texture {
                mips,
                layers,
                aspects,
            } => {
                mips != 0
                    && layers != 0
                    && aspects.valid()
                    && self.usages.0
                        & (Usage::VERTEX | Usage::INDEX | Usage::INDIRECT | Usage::UNIFORM).0
                        == 0
            }
        }
    }
}

/// Half-open byte or texture subresource ranges.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum ResourceRange {
    /// Byte range within one buffer.
    Buffer {
        /// First accessed byte.
        offset: u64,
        /// Number of bytes accessed.
        size: u64,
    },
    /// Cartesian product of a mip range, a layer range and texture aspects.
    Texture {
        /// First accessed mip level.
        base_mip: u32,
        /// Number of accessed consecutive mip levels.
        mip_count: u32,
        /// First accessed layer.
        base_layer: u32,
        /// Number of accessed consecutive layers.
        layer_count: u32,
        /// Accessed aspects.
        aspects: AspectMask,
    },
}

impl ResourceRange {
    fn fits(self, shape: ResourceShape) -> bool {
        match (self, shape) {
            (Self::Buffer { offset, size }, ResourceShape::Buffer { size: limit }) => {
                size != 0 && offset.checked_add(size).is_some_and(|end| end <= limit)
            }
            (
                Self::Texture {
                    base_mip,
                    mip_count,
                    base_layer,
                    layer_count,
                    aspects,
                },
                ResourceShape::Texture {
                    mips,
                    layers,
                    aspects: allowed,
                },
            ) => {
                mip_count != 0
                    && layer_count != 0
                    && base_mip
                        .checked_add(mip_count)
                        .is_some_and(|end| end <= mips)
                    && base_layer
                        .checked_add(layer_count)
                        .is_some_and(|end| end <= layers)
                    && allowed.contains(aspects)
            }
            _ => false,
        }
    }

    fn overlaps(self, other: Self) -> bool {
        match (self, other) {
            (
                Self::Buffer { offset, size },
                Self::Buffer {
                    offset: rhs_offset,
                    size: rhs_size,
                },
            ) => offset < rhs_offset + rhs_size && rhs_offset < offset + size,
            (
                Self::Texture {
                    base_mip,
                    mip_count,
                    base_layer,
                    layer_count,
                    aspects,
                },
                Self::Texture {
                    base_mip: rhs_mip,
                    mip_count: rhs_mip_count,
                    base_layer: rhs_layer,
                    layer_count: rhs_layer_count,
                    aspects: rhs_aspects,
                },
            ) => {
                base_mip < rhs_mip + rhs_mip_count
                    && rhs_mip < base_mip + mip_count
                    && base_layer < rhs_layer + rhs_layer_count
                    && rhs_layer < base_layer + layer_count
                    && aspects.overlaps(rhs_aspects)
            }
            _ => false,
        }
    }
}

/// Access modes for hazard detection.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Access {
    /// Reads existing contents.
    Read,
    /// Writes new contents.
    Write,
    /// Reads and modifies contents.
    ReadWrite,
}

/// Range, usage and access for a recorded GPU reference.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ResourceUse {
    /// Range of the reference.
    pub range: ResourceRange,
    /// Declared role used by this pass.
    pub usage: Usage,
    /// Whether the pass reads or modifies the range.
    pub access: Access,
}

impl ResourceUse {
    /// A convenience for constructing a byte-range reference.
    pub fn buffer(offset: u64, size: u64, usage: Usage, access: Access) -> Self {
        Self {
            range: ResourceRange::Buffer { offset, size },
            usage,
            access,
        }
    }

    pub(super) fn valid(self, lease: &ResidentLease) -> bool {
        let desc = lease.descriptor();
        desc.usages.contains(self.usage)
            && self.usage.accepts(self.access)
            && self.range.fits(desc.shape)
    }

    pub(super) fn conflicts(self, other: Self) -> bool {
        (self.access != Access::Read || other.access != Access::Read)
            && self.range.overlaps(other.range)
    }
}

struct Resident {
    // Drop the real allocation before giving its budget back.
    resource: Box<dyn Any + Send + Sync>,
    _reservation: DualReservation,
    id: AllocationId,
    key: ResourceKey,
    revision: u64,
    descriptor: ResourceDescriptor,
}

/// Shareable typed identity and lifetime of an opaque physical allocation.
///
/// A lease can be cloned and inspected without granting access to the device, resource or backend.
#[derive(Clone)]
pub struct ResidentLease(Arc<Resident>);

impl fmt::Debug for ResidentLease {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ResidentLease")
            .field("id", &self.id())
            .field("key", &self.key())
            .field("revision", &self.revision())
            .field("descriptor", &self.descriptor())
            .finish()
    }
}

impl ResidentLease {
    /// Physical allocation identity.
    pub fn id(&self) -> AllocationId {
        self.0.id
    }

    /// Immutable content identity.
    pub fn key(&self) -> ResourceKey {
        self.0.key
    }

    /// Logical revision under which this allocation was admitted.
    pub fn revision(&self) -> u64 {
        self.0.revision
    }

    /// Shape, charged bytes and permitted uses.
    pub fn descriptor(&self) -> ResourceDescriptor {
        self.0.descriptor
    }

    /// Charged logical device bytes.
    pub fn bytes(&self) -> u64 {
        self.0.descriptor.gpu_bytes
    }

    pub(crate) fn downcast_resource<T: Send + Sync + 'static>(&self) -> Option<&T> {
        self.0.resource.downcast_ref()
    }
}

/// Resources reserved before backend allocation or creation of staging copies.
#[must_use]
pub struct PendingResource {
    id: AllocationId,
    key: ResourceKey,
    revision: u64,
    descriptor: ResourceDescriptor,
    allocation: DualReservation,
    staging: Option<StagingHold>,
}

impl PendingResource {
    pub(super) fn new(
        id: AllocationId,
        key: ResourceKey,
        revision: u64,
        descriptor: ResourceDescriptor,
        mut allocation: DualReservation,
        staging_bytes: u64,
    ) -> Result<Self, SessionError> {
        let staging = if staging_bytes == 0 {
            None
        } else {
            let charge = allocation.split(Cost {
                staging: staging_bytes,
                ..Cost::default()
            })?;
            Some(StagingHold {
                _charge: Arc::new(charge),
            })
        };
        Ok(Self {
            id,
            key,
            revision,
            descriptor,
            allocation,
            staging,
        })
    }

    pub(super) fn take_staging(&mut self) -> Option<StagingHold> {
        self.staging.take()
    }

    pub(crate) fn staging_hold(&self) -> Option<StagingHold> {
        self.staging.clone()
    }

    /// The physical identity reserved for this allocation.
    pub fn id(&self) -> AllocationId {
        self.id
    }

    /// Transfers an allocation requiring no upload staging to an opaque lease.
    pub fn retain_unstaged<T: Send + Sync + 'static>(
        self,
        resource: T,
    ) -> Result<ResidentLease, SessionError> {
        if self.staging.is_some() {
            return Err(SessionError::FrameState);
        }
        Ok(self.retain(resource).0)
    }

    pub(super) fn retain<T: Send + Sync + 'static>(
        self,
        resource: T,
    ) -> (ResidentLease, Option<StagingHold>) {
        let lease = ResidentLease(Arc::new(Resident {
            resource: Box::new(resource),
            _reservation: self.allocation,
            id: self.id,
            key: self.key,
            revision: self.revision,
            descriptor: self.descriptor,
        }));
        (lease, self.staging)
    }
}

impl StreamSession {
    /// Precharges a generic resource and staging before the trusted backend allocates either.
    ///
    /// Use the full peak staging footprint, including concurrently live user-owned copies.
    /// The backend retains actual access. The lease owns a private lifetime reference only.
    pub fn reserve_resource(
        &mut self,
        key: ResourceKey,
        revision: u64,
        device_generation: u64,
        descriptor: ResourceDescriptor,
        staging_bytes: u64,
    ) -> Result<PendingResource, SessionError> {
        self.require_host()?;
        self.timeline.require_generation(device_generation)?;
        if !descriptor.valid() {
            return Err(SessionError::InvalidResource);
        }
        let allocation = self.reserve(Cost {
            gpu: descriptor.gpu_bytes,
            staging: staging_bytes,
            slots: 1,
            ..Cost::default()
        })?;
        let id = self.allocation_id(device_generation)?;
        PendingResource::new(id, key, revision, descriptor, allocation, staging_bytes)
    }

    pub(crate) fn bake_resources_fit(&self, cost: Cost) -> bool {
        [
            (&self.global, self.global.used()),
            (&self.device, self.device.used()),
        ]
        .into_iter()
        .all(|(budget, used)| {
            used.checked_add(cost)
                .is_some_and(|total| budget.cap().checked_sub(total).is_some())
        })
    }

    /// Charges both ledgers for a complete environment bake before creating
    /// any of its three backend allocations.
    pub(crate) fn reserve_bake_resources(
        &mut self,
        key: ResourceKey,
        generation: u64,
        resources: [(ResourceDescriptor, u64); 3],
    ) -> Result<[PendingResource; 3], SessionError> {
        self.require_host()?;
        self.timeline.require_generation(generation)?;
        let mut cost = Cost::default();
        for (descriptor, staging) in resources {
            if !descriptor.valid() {
                return Err(SessionError::InvalidResource);
            }
            cost = cost
                .checked_add(Cost {
                    gpu: descriptor.gpu_bytes,
                    staging,
                    slots: 1,
                    ..Cost::default()
                })
                .ok_or(SessionError::TooLarge)?;
        }
        let mut total = self.reserve(cost)?;
        let mut take = |(descriptor, staging): (ResourceDescriptor, u64)| {
            let reservation = total.split(Cost {
                gpu: descriptor.gpu_bytes,
                staging,
                slots: 1,
                ..Cost::default()
            })?;
            let id = self.allocation_id(generation)?;
            PendingResource::new(id, key, id.serial, descriptor, reservation, staging)
        };
        let [environment, specular, params] = resources;
        Ok([take(environment)?, take(specular)?, take(params)?])
    }

    pub(super) fn allocation_id(&mut self, generation: u64) -> Result<AllocationId, SessionError> {
        Ok(AllocationId {
            owner: self.owner(),
            device_generation: generation,
            serial: self.serial()?,
        })
    }

    /// Admits the readback and its recording frame together, without a retry wake.
    pub(crate) fn begin_readback(
        &mut self,
        generation: u64,
        padded_bytes: u64,
    ) -> Result<(FrameUses, PendingResource), SessionError> {
        self.require_host()?;
        self.timeline.require_generation(generation)?;
        let descriptor = ResourceDescriptor::buffer(padded_bytes, Usage::COPY_DST);
        if !descriptor.valid() {
            return Err(SessionError::InvalidResource);
        }
        let mut allocation = self.reserve_without_wake(Cost {
            gpu: padded_bytes,
            slots: 2,
            ..Cost::default()
        })?;
        let frame_slot = allocation.split(Cost {
            slots: 1,
            ..Cost::default()
        })?;
        let revision = self.serial()?;
        let key = ResourceKey {
            source: SourceId {
                namespace: 0,
                version: 0,
            },
            key: Key {
                asset: 0,
                revision,
                variant: 0,
                kind: 0,
                part: 0,
            },
        };
        let id = self.allocation_id(generation)?;
        let resource = PendingResource::new(id, key, revision, descriptor, allocation, 0)?;
        let frame = self
            .timeline
            .begin_frame(generation, revision, frame_slot, false)?;
        Ok((frame, resource))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::streaming::session::{ExecutionLane, Phase, Retirement, SessionLimits};
    use crate::streaming::{Budget, StreamHub, StreamLimits};
    use std::sync::mpsc::{self, Receiver};
    use std::time::Duration;

    const GENERATION: u64 = 1;

    fn setup() -> (
        StreamHub,
        Budget,
        Budget,
        StreamSession,
        Retirement,
        Receiver<()>,
    ) {
        let cap = Cost {
            cpu: 16 << 20,
            staging: 128,
            gpu: 128,
            slots: 64,
        };
        let global = Budget::new(cap);
        let device = Budget::new(cap);
        let hub = StreamHub::new(global.clone(), StreamLimits::default()).unwrap();
        let (send, wake) = mpsc::channel();
        let consumer = hub
            .subscribe(Arc::new(move || {
                let _ = send.send(());
            }))
            .unwrap();
        let limits = SessionLimits {
            max_frames: 1,
            ..SessionLimits::default()
        };
        let mut session = StreamSession::new(consumer, device.clone(), limits).unwrap();
        let host = session.attach_host().unwrap();
        session.activate_device(GENERATION).unwrap();
        (hub, global, device, session, host, wake)
    }

    fn staging(global: &Budget, device: &Budget, expected: u64) {
        assert_eq!(global.used().staging, expected);
        assert_eq!(device.used().staging, expected);
    }

    #[test]
    fn teardown_and_cpu_byte_drop_each_release_only_their_shared_staging_reference() {
        for cpu_first in [false, true] {
            let (_hub, global, device, mut session, host, _wake) = setup();
            let key = ResourceKey {
                source: SourceId {
                    namespace: 1,
                    version: 1,
                },
                key: Key {
                    asset: 1,
                    revision: 1,
                    variant: 0,
                    kind: 1,
                    part: 0,
                },
            };
            let pending = session
                .reserve_resource(
                    key,
                    1,
                    GENERATION,
                    ResourceDescriptor::buffer(16, Usage::COPY_DST),
                    32,
                )
                .unwrap();
            let hold = pending.staging.as_ref().unwrap().clone();
            let cpu_write = (vec![0_u8; 16], hold);
            let mut frame = session.begin_frame(GENERATION).unwrap();
            let upload = frame
                .add_pass(Phase::Upload, ExecutionLane::WGPU, &[])
                .unwrap();
            let lease = frame
                .stage_resource(
                    upload,
                    pending,
                    (),
                    ResourceRange::Buffer {
                        offset: 0,
                        size: 16,
                    },
                )
                .unwrap();
            let mut receipt = frame.seal().unwrap();
            receipt.mark_flushed().unwrap();
            staging(&global, &device, 32);

            if cpu_first {
                drop(cpu_write);
                staging(&global, &device, 32);
                assert_eq!(host.retire_device(GENERATION), 1);
            } else {
                assert_eq!(host.retire_device(GENERATION), 1);
                staging(&global, &device, 32);
                drop(cpu_write);
            }
            staging(&global, &device, 0);
            assert_eq!(device.used().gpu, 16);
            drop(lease);
            assert_eq!(device.used(), Cost::default());
        }
    }

    #[test]
    fn readback_admission_charges_two_slots_and_never_registers_a_refused_retry() {
        let (_hub, global, device, mut session, _host, wake) = setup();
        let held_bytes = device
            .reserve(Cost {
                gpu: 16,
                ..Cost::default()
            })
            .unwrap();
        assert!(matches!(
            session.begin_readback(GENERATION, 128),
            Err(SessionError::Budget(_))
        ));
        drop(held_bytes);
        assert_eq!(
            wake.recv_timeout(Duration::from_millis(60)),
            Err(mpsc::RecvTimeoutError::Timeout)
        );

        let blocker = session.begin_frame(GENERATION).unwrap();
        assert!(matches!(
            session.begin_readback(GENERATION, 16),
            Err(SessionError::Capacity)
        ));
        assert_eq!(device.used().slots, 1);
        assert_eq!(device.used().gpu, 0);
        drop(blocker);
        assert_eq!(
            wake.recv_timeout(Duration::from_millis(60)),
            Err(mpsc::RecvTimeoutError::Timeout)
        );

        let (frame, pending) = session.begin_readback(GENERATION, 16).unwrap();
        assert_eq!(pending.id().device_generation, GENERATION);
        assert_eq!(session.stats().held_frames, 1);
        assert_eq!(global.used().slots, 2);
        assert_eq!(device.used().slots, 2);
        assert_eq!(device.used().gpu, 16);
        drop(frame);
        assert_eq!(device.used().slots, 1);
        assert_eq!(device.used().gpu, 16);
        drop(pending);
        assert_eq!(global.used().slots, 0);
        assert_eq!(device.used(), Cost::default());
    }
}
