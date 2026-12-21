//! Stream receipts tied to the host's real staged upload batches.

use std::collections::BTreeMap;
use std::sync::Arc;

mod admission;
mod staging;
pub(in crate::renderer) use admission::{BindingRead, DrawPass, DrawReads, ReadFootprint};
pub(super) use staging::AdmissionCursor;

use super::cooked::uses::EnvironmentRead;
use super::cooked::{SampledView, TextureIdentity, TexturePin, TextureSelection, UploadTotals};
use super::{Binding, GeometryDrawPin, Streaming};
use crate::handle::{BufferHandle, TextureHandle};
use crate::renderer::mirrors::BufferPin;
use crate::streaming::session::{
    Access, AllocationId, CompletionToken, DeferredUploads, ExecutionLane, FrameId, FrameUses,
    GeometryIntent, PassId, Phase, Receipt, ResidentLease, ResourceUse, SessionError,
    SubmittedFrame, Usage,
};
use crate::streaming::texture::TextureRuntime;
use crate::upload::{Batch, BatchState, StreamUpload};

type Bindings = BTreeMap<BufferHandle, Binding>;

pub(super) struct StagedUpload {
    pub(super) binding: UploadBinding,
    // An upload-only proposal keeps the published or fallback bindings on reopen.
    pub(super) draw: bool,
    pub(super) guard: Option<Arc<StreamUpload>>,
    pub(super) batch: Arc<Batch>,
}

pub(super) enum UploadBinding {
    Buffer(Binding),
    Texture(TextureIdentity),
    Geometry {
        intent: Arc<GeometryIntent>,
        allocation: AllocationId,
    },
    BakeUniform(AllocationId),
    ClusterInput(AllocationId),
}

impl UploadBinding {
    fn current(&self, bindings: &Bindings, runtime: Option<&TextureRuntime>) -> bool {
        match self {
            Self::Buffer(binding) => current(bindings, *binding),
            Self::BakeUniform(_) | Self::ClusterInput(_) => true,
            Self::Geometry { intent, .. } => intent.current(),
            Self::Texture(texture) => runtime.is_some_and(|runtime| texture.current(runtime)),
        }
    }

    fn carried_by(&self, frame: &FrameUses) -> bool {
        match self {
            Self::Buffer(binding) => frame.buffer_candidate(binding.target).is_some(),
            Self::BakeUniform(_) | Self::ClusterInput(_) => false,
            Self::Geometry { intent, allocation } => frame
                .geometry_candidate(intent)
                .is_some_and(|candidate| candidate.lease().id() == *allocation),
            Self::Texture(texture) => frame
                .texture_candidate(&texture.intent)
                .is_some_and(|candidate| candidate.lease().id() == texture.id),
        }
    }

    fn texture_bytes(&self) -> u64 {
        match self {
            Self::Buffer(_)
            | Self::BakeUniform(_)
            | Self::ClusterInput(_)
            | Self::Geometry { .. } => 0,
            Self::Texture(texture) => texture.intent.upload_bytes(),
        }
    }
    fn copied_mip_bytes(&self) -> u64 {
        match self {
            Self::Texture(texture) => texture.intent.bytes() - texture.intent.upload_bytes(),
            _ => 0,
        }
    }

    fn geometry_bytes(&self) -> u64 {
        match self {
            Self::Geometry { intent, .. } => intent.bytes(),
            _ => 0,
        }
    }
}

#[derive(Default)]
pub(in crate::renderer) struct PassPins {
    pub(in crate::renderer) buffers: Vec<BufferHandle>,
    pub(in crate::renderer) textures: Vec<TextureHandle>,
    pub(in crate::renderer) color_write: bool,
    pub(in crate::renderer) geometry: Vec<GeometryDrawPin>,
    pub(super) geometry_slots: Vec<usize>,
    pub(in crate::renderer) geometry_cut: Option<u64>,
    pub(in crate::renderer) geometry_work: [u64; 2],
}

impl PassPins {
    pub(super) fn capacities(&self) -> [usize; 4] {
        [
            self.buffers.capacity(),
            self.textures.capacity(),
            self.geometry.capacity(),
            self.geometry_slots.capacity(),
        ]
    }

    pub(super) fn clear(&mut self) {
        for pin in &self.geometry {
            self.geometry_slots[pin.slot] = usize::MAX;
        }
        self.geometry.clear();
        self.buffers.clear();
        self.textures.clear();
        self.color_write = false;
        self.geometry_cut = None;
        self.geometry_work = [0; 2];
    }
}

pub(super) struct Reselection {
    pub(super) binding: Binding,
    pub(super) lease: ResidentLease,
    queued: bool,
}

impl Reselection {
    fn new(binding: Binding, lease: ResidentLease) -> Self {
        Self {
            binding,
            lease,
            queued: false,
        }
    }

    pub(super) fn id(&self) -> AllocationId {
        self.lease.id()
    }
}

pub(super) struct Recording {
    pub(super) uploads: Vec<StagedUpload>,
    pub(super) frame: FrameUses,
    pub(super) upload_remaining: u64,
    pub(super) capacity_pending: bool,
    pub(super) draw_footprint: Option<ReadFootprint>,
    selected: BTreeMap<BufferHandle, Reselection>,
    drawn: Bindings,
    pub(super) textures: BTreeMap<TextureHandle, TextureSelection>,
    pub(super) drawn_textures: BTreeMap<TextureHandle, TextureIdentity>,
    pub(super) upload_pass: Option<PassId>,
    pub(super) cluster_draw: Option<super::cluster::ArgumentRead>,
    pub(super) draw_passes: Vec<PassId>,
    has_readback: bool,
    track_buffer_uses: bool,
}

enum PendingWork {
    Sealed(Receipt),
    Deferred(DeferredUploads),
}

pub(super) struct EncodedStream {
    uploads: Vec<StagedUpload>,
    work: PendingWork,
    // Ticket for the latest command buffer's frame, which can differ from a carried write's ticket.
    batches: Arc<Batch>,
    drawn: Bindings,
    drawn_textures: BTreeMap<TextureHandle, TextureIdentity>,
    totals: Option<Arc<UploadTotals>>,
}

/// The recorded streaming work of a frame, awaiting host admission and backend submission.
///
/// Keep it alongside the command buffers and upload batches from the same frame.
pub struct StreamFrameReceipt {
    uploads: ReceiptUploads,
    draws: Vec<TextureIdentity>,
    receipt: Receipt,
}

struct ReceiptUpload {
    guard: Arc<StreamUpload>,
    texture_bytes: u64,
    copied_mip_bytes: u64,
    geometry_bytes: u64,
}

struct ReceiptUploads {
    writes: Vec<ReceiptUpload>,
    totals: Option<Arc<UploadTotals>>,
    counted_flush: bool,
}

impl ReceiptUploads {
    fn note_flushed(&mut self) {
        if let Some(totals) = &self.totals
            && !self.counted_flush
        {
            record_upload_totals(
                self.writes.iter().filter(|write| write.guard.consumed()),
                &totals.flushed,
                &totals.geometry_flushed,
            );
            self.counted_flush = true;
        }
    }

    fn note_submitted(&mut self) {
        self.note_flushed();
        if let Some(totals) = &self.totals {
            record_upload_totals(
                self.writes.iter(),
                &totals.submitted,
                &totals.geometry_submitted,
            );
            let copied = self.writes.iter().fold(0_u64, |bytes, write| {
                bytes.saturating_add(write.copied_mip_bytes)
            });
            if copied != 0 {
                UploadTotals::add(&totals.copied, copied);
            }
        }
    }
}

fn record_upload_totals<'a>(
    writes: impl Iterator<Item = &'a ReceiptUpload>,
    texture: &std::sync::atomic::AtomicU64,
    geometry: &super::cooked::GeometryUploadTotals,
) {
    let mut texture_bytes = 0_u64;
    let mut geometry_bytes = 0_u64;
    let mut geometry_pages = 0_u64;
    for upload in writes {
        texture_bytes = texture_bytes.saturating_add(upload.texture_bytes);
        geometry_bytes = geometry_bytes.saturating_add(upload.geometry_bytes);
        geometry_pages += u64::from(upload.geometry_bytes != 0);
    }
    if texture_bytes != 0 {
        UploadTotals::add(texture, texture_bytes);
    }
    if geometry_pages != 0 {
        UploadTotals::add(&geometry.bytes, geometry_bytes);
        UploadTotals::add(&geometry.pages, geometry_pages);
    }
}

impl Drop for ReceiptUploads {
    fn drop(&mut self) {
        self.note_flushed();
    }
}

impl StreamFrameReceipt {
    /// The identity used by the host to construct completion evidence.
    pub fn id(&self) -> FrameId {
        self.receipt.id()
    }

    /// Arms the writes after admission and immediately before the host flushes both upload batches.
    pub fn mark_flushed(&mut self) -> Result<(), SessionError> {
        if self.draws.iter().any(|draw| !draw.admissible()) {
            return Err(SessionError::StaleTarget);
        }
        self.receipt.mark_flushed()?;
        for write in &self.uploads.writes {
            write.guard.arm();
        }
        Ok(())
    }

    /// Hands over actual submission evidence for the work in this frame.
    pub fn mark_submitted(
        &mut self,
        evidence: &[CompletionToken],
    ) -> Result<SubmittedFrame, SessionError> {
        if self
            .uploads
            .writes
            .iter()
            .any(|upload| !upload.guard.consumed())
        {
            return Err(SessionError::FrameState);
        }
        let submitted = self.receipt.mark_submitted(evidence)?;
        self.uploads.note_submitted();
        Ok(submitted)
    }

    /// Keeps flushed work charged when the backend did not provide submission evidence.
    pub fn quarantine(self) {
        drop(self.uploads);
        self.receipt.quarantine();
    }
}

fn current(bindings: &Bindings, binding: Binding) -> bool {
    bindings.get(&binding.handle()) == Some(&binding)
}

impl EncodedStream {
    pub(super) fn batch_state(&self) -> BatchState {
        self.batches.state()
    }

    pub(super) fn can_admit(&self, streaming: &Streaming) -> bool {
        self.batch_state() == BatchState::Pending
            && matches!(self.work, PendingWork::Sealed(_))
            && self
                .drawn
                .values()
                .all(|&binding| current(&streaming.bindings, binding))
            && self.drawn_textures.values().all(|texture| {
                streaming
                    .texture_runtime()
                    .is_some_and(|runtime| texture.current(runtime))
            })
            && self.uploads_current(streaming)
            && self.uploads.iter().all(|upload| {
                matches!(
                    upload.batch.state(),
                    BatchState::Pending | BatchState::Deferred
                )
            })
    }

    pub(super) fn can_reopen(&self, streaming: &Streaming) -> bool {
        self.batch_state() != BatchState::Pending
            && !self.uploads.is_empty()
            && self.uploads_current(streaming)
            && self
                .uploads
                .iter()
                .all(|upload| upload.batch.state() == BatchState::Deferred)
    }

    pub(super) fn uploads_current(&self, streaming: &Streaming) -> bool {
        self.uploads.iter().all(|upload| {
            upload.guard.is_some()
                && upload
                    .binding
                    .current(&streaming.bindings, streaming.texture_runtime())
        })
    }

    pub(super) fn cancel_uploads(&mut self) {
        for upload in &mut self.uploads {
            upload.guard = None;
        }
    }

    pub(super) fn texture_uploads(&self) -> impl Iterator<Item = &TextureIdentity> {
        self.uploads
            .iter()
            .filter_map(|upload| match &upload.binding {
                UploadBinding::Buffer(_)
                | UploadBinding::BakeUniform(_)
                | UploadBinding::ClusterInput(_)
                | UploadBinding::Geometry { .. } => None,
                UploadBinding::Texture(texture) => Some(texture),
            })
    }

    pub(super) fn upload_bindings(&self) -> impl Iterator<Item = Binding> + use<'_> {
        self.uploads
            .iter()
            .filter_map(|upload| match upload.binding {
                UploadBinding::Buffer(binding) => Some(binding),
                UploadBinding::Texture(_)
                | UploadBinding::BakeUniform(_)
                | UploadBinding::ClusterInput(_)
                | UploadBinding::Geometry { .. } => None,
            })
    }

    pub(super) fn keep_uploads(mut self) -> Option<Self> {
        let mut abandoned = None;
        let mut count = 0;
        for upload in &self.uploads {
            if let UploadBinding::BakeUniform(id) | UploadBinding::ClusterInput(id) = upload.binding
            {
                *abandoned
                    .get_or_insert([id; crate::streaming::session::MAX_TRANSIENT_UPLOADS])
                    .get_mut(count)? = id;
                count += 1;
            }
        }
        self.uploads.retain(|upload| {
            !matches!(
                upload.binding,
                UploadBinding::BakeUniform(_) | UploadBinding::ClusterInput(_)
            )
        });
        if self.uploads.is_empty() {
            return None;
        }
        self.drawn.clear();
        self.drawn_textures.clear();
        if let PendingWork::Sealed(receipt) = self.work {
            self.work = PendingWork::Deferred(
                receipt
                    .defer_many(abandoned.as_ref().map_or(&[][..], |ids| &ids[..count]))
                    .ok()?,
            );
        }
        Some(self)
    }

    fn reopen(self) -> Result<(FrameUses, Vec<StagedUpload>), SessionError> {
        let PendingWork::Deferred(work) = self.work else {
            return Err(SessionError::FrameState);
        };
        let frame = work.reopen()?;
        if self
            .uploads
            .iter()
            .any(|upload| !upload.binding.carried_by(&frame))
        {
            return Err(SessionError::StaleTarget);
        }
        Ok((frame, self.uploads))
    }

    pub(super) fn into_receipt(self) -> Result<StreamFrameReceipt, SessionError> {
        let PendingWork::Sealed(receipt) = self.work else {
            return Err(SessionError::FrameState);
        };
        let uploads = self
            .uploads
            .into_iter()
            .map(|upload| {
                let guard = upload.guard.ok_or(SessionError::StaleTarget)?;
                Ok(ReceiptUpload {
                    guard,
                    texture_bytes: upload.binding.texture_bytes(),
                    copied_mip_bytes: upload.binding.copied_mip_bytes(),
                    geometry_bytes: upload.binding.geometry_bytes(),
                })
            })
            .collect::<Result<_, SessionError>>()?;
        Ok(StreamFrameReceipt {
            uploads: ReceiptUploads {
                writes: uploads,
                totals: self.totals,
                counted_flush: false,
            },
            draws: self.drawn_textures.into_values().collect(),
            receipt,
        })
    }
}

impl Recording {
    pub(super) fn geometry_upload_count(&self) -> usize {
        self.uploads
            .iter()
            .filter(|upload| matches!(upload.binding, UploadBinding::Geometry { .. }))
            .count()
    }

    pub(super) fn selected_count(&self) -> usize {
        self.selected.len()
    }

    pub(super) fn selected(&self) -> &BTreeMap<BufferHandle, Reselection> {
        &self.selected
    }

    pub(super) fn selected_textures(&self) -> &BTreeMap<TextureHandle, TextureSelection> {
        &self.textures
    }

    pub(super) fn sampled_view(&self, handle: TextureHandle) -> Option<SampledView<'_>> {
        self.textures.get(&handle)?.sampled_view()
    }

    pub(super) fn queue_texture(
        &mut self,
        used: &mut PassPins,
        pin: &TexturePin,
    ) -> Result<(), SessionError> {
        self.textures
            .get_mut(&pin.handle)
            .ok_or(SessionError::StaleTarget)?
            .record_pin(&mut used.textures, pin, used.color_write)
    }

    pub(super) fn texture_uploads(&self) -> impl Iterator<Item = &TextureIdentity> {
        self.uploads
            .iter()
            .filter_map(|upload| match &upload.binding {
                UploadBinding::Buffer(_)
                | UploadBinding::BakeUniform(_)
                | UploadBinding::ClusterInput(_)
                | UploadBinding::Geometry { .. } => None,
                UploadBinding::Texture(texture) => Some(texture),
            })
    }

    pub(super) fn upload_bindings(&self) -> impl Iterator<Item = Binding> + use<'_> {
        self.uploads
            .iter()
            .filter_map(|upload| match upload.binding {
                UploadBinding::Buffer(binding) => Some(binding),
                UploadBinding::Texture(_)
                | UploadBinding::BakeUniform(_)
                | UploadBinding::ClusterInput(_)
                | UploadBinding::Geometry { .. } => None,
            })
    }

    pub(super) fn queue_draw_pin(
        &mut self,
        used: &mut Vec<BufferHandle>,
        pin: &BufferPin,
    ) -> Result<(), SessionError> {
        // Check the exact selection on every material bind, even after this pass has queued it.
        let selection = self
            .selected
            .get_mut(&pin.handle)
            .filter(|selection| selection.id() == pin.lease.id())
            .ok_or(SessionError::InvalidResource)?;
        if !selection.queued {
            used.push(pin.handle);
            selection.queued = true;
        }
        Ok(())
    }

    pub(super) fn record_pins(
        &mut self,
        handles: &[BufferHandle],
        textures: &[TextureHandle],
        main_color: bool,
        environment: Option<EnvironmentRead<'_>>,
        geometry: &[GeometryDrawPin],
        cut: Option<u64>,
    ) -> Result<(), SessionError> {
        let after = environment
            .as_ref()
            .and_then(|reads| reads.after)
            .or(self.upload_pass);
        let phase = if main_color || geometry.is_empty() {
            Phase::Draw
        } else {
            Phase::Depth
        };
        if !geometry.is_empty() {
            self.frame.prepare_geometry_reads(
                handles
                    .len()
                    .saturating_add(textures.len())
                    .saturating_add(2 * usize::from(environment.is_some()))
                    .saturating_add(self.cluster_draw.as_ref().filter(|_| main_color).map_or(
                        0,
                        |cluster| {
                            cluster
                                .compact
                                .as_ref()
                                .map_or(1, |read| 2 + usize::from(read.legacy))
                        },
                    )),
                geometry.len(),
            )?;
        }
        let cluster = main_color.then_some(self.cluster_draw.as_ref()).flatten();
        let compute = cluster.map(|cluster| {
            cluster
                .compact
                .as_ref()
                .map_or(cluster.compute, |read| read.compute)
        });
        let pass = match (after, compute) {
            (Some(after), Some(compute)) => {
                self.frame
                    .add_pass(phase, ExecutionLane::WGPU, &[after, compute])?
            }
            (None, Some(compute)) => self
                .frame
                .add_pass(phase, ExecutionLane::WGPU, &[compute])?,
            (_, None) => self
                .frame
                .add_pass(phase, ExecutionLane::WGPU, after.as_slice())?,
        };
        if let Some(cluster) = cluster {
            if cluster.compact.as_ref().is_none_or(|read| read.legacy) {
                self.frame.record_use(
                    pass,
                    &cluster.lease,
                    ResourceUse::buffer(0, cluster.lease.bytes(), Usage::INDIRECT, Access::Read),
                )?;
            }
            if let Some(read) = &cluster.compact {
                for (offset, size, usage) in [
                    (0, read.argument_bytes, Usage::INDIRECT),
                    (
                        read.argument_bytes,
                        read.scratch.bytes() - read.argument_bytes,
                        Usage::INDEX,
                    ),
                ] {
                    self.frame.record_use(
                        pass,
                        &read.scratch,
                        ResourceUse::buffer(offset, size, usage, Access::Read),
                    )?;
                }
            }
        }
        if let Some(reads) = environment {
            reads.record(&mut self.frame, pass)?;
        }
        for handle in handles {
            // Selection identities are frozen between material sync and the end of recording.
            let selection = self
                .selected
                .get_mut(handle)
                .ok_or(SessionError::InvalidResource)?;
            selection.queued = false;
            self.frame.record_use(
                pass,
                &selection.lease,
                ResourceUse::buffer(
                    0,
                    selection.binding.target.size,
                    Usage::STORAGE,
                    Access::Read,
                ),
            )?;
            if self.track_buffer_uses {
                self.frame
                    .mark_buffer_draw(pass, selection.binding.target, &selection.lease)?;
            }
            self.drawn.insert(*handle, selection.binding);
        }
        for handle in textures {
            let selection = self
                .textures
                .get_mut(handle)
                .ok_or(SessionError::StaleTarget)?;
            selection.record(&mut self.frame, pass, main_color)?;
            self.drawn_textures
                .insert(*handle, selection.identity.clone());
        }
        if !geometry.is_empty() {
            for pin in geometry {
                self.frame.record_geometry(
                    pass,
                    &pin.candidate,
                    pin.vertices.clone(),
                    pin.indices.clone(),
                    main_color && pin.color,
                )?;
            }
            self.frame
                .record_geometry_cut(cut.ok_or(SessionError::InvalidUse)?)?;
        }
        self.draw_passes.push(pass);
        Ok(())
    }

    pub(super) fn record_readback(&mut self, lease: &ResidentLease) -> Result<(), SessionError> {
        let dependencies = if self.draw_passes.is_empty() {
            self.upload_pass.as_slice()
        } else {
            self.draw_passes.as_slice()
        };
        let pass = self
            .frame
            .add_pass(Phase::Readback, ExecutionLane::WGPU, dependencies)?;
        self.frame.record_use(
            pass,
            lease,
            ResourceUse::buffer(0, lease.bytes(), Usage::COPY_DST, Access::Write),
        )?;
        self.has_readback = true;
        Ok(())
    }

    pub(super) fn seal(
        self,
        batches: Arc<Batch>,
        totals: Option<Arc<UploadTotals>>,
    ) -> Result<Option<EncodedStream>, SessionError> {
        if !self.has_readback
            && self.draw_passes.is_empty()
            && self.drawn_textures.is_empty()
            && self.uploads.is_empty()
            && !self.frame.has_geometry_paint()
        {
            return Ok(None);
        }
        Ok(Some(EncodedStream {
            uploads: self.uploads,
            work: PendingWork::Sealed(self.frame.seal()?),
            drawn: self.drawn,
            drawn_textures: self.drawn_textures,
            totals,
            batches,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::RenderError;
    use crate::renderer::scratch_tests::count_allocations;
    use crate::streaming::session::{
        BufferTarget, ResourceDescriptor, SessionLimits, StreamSession,
    };
    use crate::streaming::{Budget, Cost, Key, ResourceKey, SourceId, StreamHub, StreamLimits};

    const KEY: ResourceKey = ResourceKey {
        source: SourceId {
            namespace: 1,
            version: 1,
        },
        key: Key {
            asset: 1,
            revision: 1,
            kind: 1,
            variant: 0,
            part: 0,
        },
    };

    fn lease(session: &mut StreamSession) -> ResidentLease {
        session
            .reserve_resource(KEY, 1, 1, ResourceDescriptor::buffer(16, Usage::STORAGE), 0)
            .unwrap()
            .retain_unstaged(())
            .unwrap()
    }

    fn selections(
        count: u32,
    ) -> (
        Streaming,
        Vec<BufferPin>,
        crate::streaming::session::Retirement,
    ) {
        let budget = || {
            Budget::new(Cost {
                cpu: 32 << 20,
                gpu: 4096,
                staging: 4096,
                slots: 512,
            })
        };
        let hub = StreamHub::new(budget(), StreamLimits::default()).unwrap();
        let mut session = StreamSession::new(
            hub.subscribe(Arc::new(|| {})).unwrap(),
            budget(),
            SessionLimits {
                max_bindings: count as usize,
                max_uses: 2 * count as usize,
                ..SessionLimits::default()
            },
        )
        .unwrap();
        let retirement = session.attach_host().unwrap();
        session.activate_device(1).unwrap();
        let mut selected = BTreeMap::new();
        let mut pins = Vec::new();
        for slot in 0..count {
            let target = BufferTarget {
                scene_id: 1,
                slot,
                generation: 2,
                logical_revision: 1,
                size: 16,
                device_generation: 1,
            };
            assert!(session.bind_buffer(target, KEY).unwrap());
            let binding = Binding {
                target,
                key: KEY,
                revision: 1,
                evicted: false,
            };
            let pin = BufferPin {
                handle: binding.handle(),
                lease: lease(&mut session),
            };
            selected.insert(pin.handle, Reselection::new(binding, pin.lease.clone()));
            pins.push(pin);
        }
        let recording = Recording {
            uploads: Vec::new(),
            upload_remaining: u64::MAX,
            capacity_pending: false,
            draw_footprint: None,
            frame: session.begin_frame(1).unwrap(),
            selected,
            drawn: BTreeMap::new(),
            textures: BTreeMap::new(),
            drawn_textures: BTreeMap::new(),
            upload_pass: None,
            cluster_draw: None,
            draw_passes: Vec::new(),
            has_readback: false,
            track_buffer_uses: false,
        };
        let streaming = Streaming {
            session,
            bindings: BTreeMap::new(),
            next_binding: 0,
            caller_upload_allowance: None,
            host_upload_allowance: None,
            policy_upload_allowance: None,
            selected: BTreeMap::new(),
            cooked: None,
            admission: AdmissionCursor::default(),
            selection_revision: 0,
            capacity_block: None,
            geometry_receipt_view: None,
            geometry_binding_revision: 0,
            buffer_paint_pending: false,
            recording: Some(recording),
            pass_pins: PassPins::default(),
            pending: None,
        };
        (streaming, pins, retirement)
    }

    #[test]
    fn pass_queues_each_selection_once_in_first_use_order_at_the_binding_limit() {
        eprintln!(
            "per selection: stage A={} B, stage B={} B, pass queue entry={} B",
            std::mem::size_of::<(Binding, ResidentLease)>(),
            std::mem::size_of::<Reselection>(),
            std::mem::size_of::<BufferHandle>(),
        );
        for count in [1, 4, 128, 129] {
            let (mut stream, pins, _retirement) = selections(count);
            let expected: Vec<_> = pins.iter().rev().map(|pin| pin.handle).collect();
            let (_, allocations) = count_allocations(|| stream.record_draws(&[]).unwrap());
            assert_eq!(allocations, 0);
            assert!(stream.recording.as_ref().unwrap().draw_passes.is_empty());
            let mut used = Vec::new();
            for pass_count in [1, 2] {
                stream
                    .queue_draw_pins(
                        &mut used,
                        pins.iter()
                            .rev()
                            .chain(pins.iter())
                            .chain(pins.iter().rev()),
                    )
                    .unwrap();
                assert_eq!(used, expected, "{count} selected bindings");
                stream.record_draws(&used).unwrap();
                used.clear();
                let recording = stream.recording.as_ref().unwrap();
                assert_eq!(recording.draw_passes.len(), pass_count);
                assert_eq!(recording.drawn.len(), count as usize);
                assert!(
                    recording
                        .selected
                        .values()
                        .all(|selection| !selection.queued)
                );
            }

            stream.queue_draw_pins(&mut used, pins.iter()).unwrap();
            let recording = stream.recording.as_mut().unwrap();
            assert!(matches!(
                recording.record_pins(&used, &[], true, None, &[], None),
                Err(SessionError::Capacity)
            ));
            assert_eq!(recording.draw_passes.len(), 2);
            drop(stream.recording.take());
            assert_eq!(stream.session.stats().held_frames, 0);
            assert!(stream.session.begin_frame(1).is_ok());
        }
    }

    #[test]
    fn a_valid_duplicate_cannot_hide_stale_or_missing_pin_identity() {
        let (mut stream, pins, _retirement) = selections(2);
        let a = &pins[0];
        let b = &pins[1];
        assert_eq!(a.lease.key(), b.lease.key());
        assert_ne!(a.lease.id(), b.lease.id());
        let stale = BufferPin {
            handle: a.handle,
            lease: lease(&mut stream.session),
        };
        let wrong_selection = BufferPin {
            handle: a.handle,
            lease: b.lease.clone(),
        };
        let reused_slot = BufferPin {
            handle: BufferHandle::from_raw_parts(a.handle.index(), a.handle.generation() - 1),
            lease: a.lease.clone(),
        };
        let mut used = Vec::new();
        let recording = stream.recording.as_mut().unwrap();
        for pin in [a, a, b, a] {
            recording.queue_draw_pin(&mut used, pin).unwrap();
        }
        for pin in [&stale, &wrong_selection, &reused_slot] {
            assert!(matches!(
                recording.queue_draw_pin(&mut used, pin),
                Err(SessionError::InvalidResource)
            ));
        }
        assert_eq!(used, [a.handle, b.handle]);
        stream.record_draws(&used).unwrap();
        drop(stream.recording.take());
        assert_eq!(stream.session.stats().held_frames, 0);
        assert!(matches!(
            stream.queue_draw_pins(&mut used, std::iter::once(a)),
            Err(RenderError::ResourceUnavailable(_))
        ));
        assert!(stream.record_draws(&[]).is_ok());
    }
}
