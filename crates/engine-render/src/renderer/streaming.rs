//! Scoped buffer and cooked texture streaming on one host submission timeline.

mod cooked;
mod frames;

use std::collections::BTreeMap;

use super::mirrors::{lookup, BufferMirror, BufferPin, MaterialBindings, MaterialGpu};
use super::{RenderSettings, Renderer};
use crate::error::RenderError;
use crate::handle::{BufferHandle, MaterialHandle, Scoped};
use crate::scene::Scene;
use crate::streaming::{
    session::{
        BufferStatus, BufferTarget, FrameUses, PageClient, PendingResource, ResidentLease,
        Retirement, ServiceReport, SessionError, SessionStats, StreamSession, SubmittedFrame,
        TextureWait,
    },
    texture::{Rejection, TextureRuntime},
    Budget, ResourceKey,
};
use crate::upload::{BatchState, UploadQueue};

pub(super) use cooked::uses::{
    bake_staging_cost, BakeCubes, BakeFrameReads, BakeUniforms, CubeShape, EnvironmentRead,
};
use cooked::{texture_handle, texture_is_live, Cooked};
pub(super) use cooked::{CookedSlots, SampledView, TexturePin};
use frames::BindingRead;
pub use frames::StreamFrameReceipt;
use frames::{AdmissionCursor, EncodedStream, Recording, Reselection};
pub(super) use frames::{DrawPass, DrawReads, PassPins};

pub(super) struct Streaming {
    session: StreamSession,
    bindings: BTreeMap<BufferHandle, Binding>,
    next_binding: u64,
    caller_upload_allowance: Option<u64>,
    host_upload_allowance: Option<u64>,
    selected: BTreeMap<BufferHandle, StreamMirror>,
    cooked: Option<Box<Cooked>>,
    admission: AdmissionCursor,
    selection_revision: u64,
    capacity_block: Option<CapacityBlock>,
    buffer_paint_pending: bool,
    recording: Option<Recording>,
    pending: Option<EncodedStream>,
}

/// The facts about output and render configuration known at frame entry.
/// Scene revisions track camera, visibility, material, and environment edits.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct ReceiptView {
    pub(super) scene: u64,
    pub(super) revision: u64,
    pub(super) generation: u64,
    pub(super) settings: RenderSettings,
    pub(super) size: [u32; 2],
    pub(super) format: wgpu::TextureFormat,
    pub(super) intermediate: Option<wgpu::TextureFormat>,
    pub(super) readback: bool,
}

struct CapacityBlock {
    view: ReceiptView,
    texture_revision: u64,
    buffer_epoch: u64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Binding {
    target: BufferTarget,
    key: ResourceKey,
    revision: u64,
    evicted: bool,
}

impl Binding {
    fn handle(self) -> BufferHandle {
        BufferHandle::from_raw_parts(self.target.slot, self.target.generation)
    }
}

struct StreamMirror {
    mirror: BufferMirror,
    lease: ResidentLease,
}

fn target(scene: &Scene, handle: BufferHandle, device_generation: u64) -> Option<BufferTarget> {
    let entry = scene.buffers.get(handle.index(), handle.generation())?;
    Some(BufferTarget {
        scene_id: scene.id(),
        slot: handle.index(),
        generation: handle.generation(),
        logical_revision: entry.write_revision,
        size: entry.size,
        device_generation,
    })
}

fn current(scene: &Scene, expected: BufferTarget, device_generation: u64) -> bool {
    target(
        scene,
        BufferHandle::from_raw_parts(expected.slot, expected.generation),
        device_generation,
    ) == Some(expected)
}

pub(super) fn stream_error(error: SessionError) -> RenderError {
    RenderError::ResourceUnavailable(format!("streaming storage buffer: {error}"))
}

impl Renderer {
    /// Attaches an opt-in stream session and claims its completion capability for the host.
    pub fn attach_streaming(
        &mut self,
        mut session: StreamSession,
    ) -> Result<Retirement, SessionError> {
        if self.streaming.is_some() {
            return Err(SessionError::HostAlreadyAttached);
        }
        let retirement = session.attach_host()?;
        session.activate_device(self.device_generation)?;
        self.streaming = Some(Box::new(Streaming {
            session,
            bindings: BTreeMap::new(),
            next_binding: 0,
            caller_upload_allowance: None,
            host_upload_allowance: None,
            selected: BTreeMap::new(),
            cooked: None,
            admission: AdmissionCursor::default(),
            selection_revision: 0,
            capacity_block: None,
            buffer_paint_pending: false,
            recording: None,
            pending: None,
        }));
        Ok(retirement)
    }

    /// Selects the replacement device's ledger after renderer device invalidation.
    pub fn replace_streaming_device(&mut self, budget: Budget) -> Result<(), SessionError> {
        self.streaming
            .as_mut()
            .ok_or(SessionError::HostNotAttached)?
            .session
            .replace_device(self.device_generation, budget)
    }

    /// Binds a scoped storage buffer to a matching whole-buffer Bytes page.
    pub fn bind_stream_buffer(
        &mut self,
        scene: &Scene,
        handle: Scoped<BufferHandle>,
        key: ResourceKey,
    ) -> Result<(), SessionError> {
        let handle = scene
            .resolve(handle)
            .map_err(|_| SessionError::StaleTarget)?;
        let target =
            target(scene, handle, self.device_generation).ok_or(SessionError::StaleTarget)?;
        if self.device.as_ref().is_some_and(|device| {
            let limits = device.limits();
            target.size > limits.max_buffer_size
                || target.size > limits.max_storage_buffer_binding_size
        }) {
            return Err(SessionError::TooLarge);
        }
        self.validate_stream_bindings(scene);
        let streaming = self
            .streaming
            .as_mut()
            .ok_or(SessionError::HostNotAttached)?;
        let revision = streaming
            .next_binding
            .checked_add(1)
            .ok_or(SessionError::IdentityExhausted)?;
        if streaming.session.bind_buffer(target, key)? {
            streaming.next_binding = revision;
            streaming.capacity_block = None;
            streaming.bindings.insert(
                handle,
                Binding {
                    target,
                    key,
                    revision,
                    evicted: false,
                },
            );
            streaming.cancel_stale_uploads();
        }
        Ok(())
    }

    /// Cancels one scoped storage buffer and selects its Scene fallback.
    pub fn unbind_stream_buffer(&mut self, scene: &Scene, handle: Scoped<BufferHandle>) -> bool {
        let Ok(handle) = scene.resolve(handle) else {
            return false;
        };
        let Some(streaming) = &mut self.streaming else {
            return false;
        };
        let Some(binding) = streaming
            .bindings
            .get(&handle)
            .filter(|binding| binding.target.scene_id == scene.id())
        else {
            return false;
        };
        streaming.capacity_block = None;
        streaming.session.unbind_buffer(binding.target);
        streaming.bindings.remove(&handle);
        streaming.retain_selected(|selected, _| selected != handle);
        streaming.cancel_stale_uploads();
        self.prune_stream_materials();
        true
    }

    /// Caps the new streaming upload bytes each recording can stage until this cap is replaced.
    ///
    /// The effective allowance also respects any host cap and the session budgets. `None` clears
    /// the caller cap. Deferred streaming writes have already been staged and do not use it.
    pub fn set_stream_upload_allowance(&mut self, allowance: Option<u64>) {
        if let Some(streaming) = &mut self.streaming {
            let before = streaming.effective_upload_allowance();
            streaming.caller_upload_allowance = allowance;
            streaming.wake_increased_upload_allowance(before);
        }
    }

    pub(crate) fn set_host_stream_upload_allowance(&mut self, allowance: Option<u64>) {
        if let Some(streaming) = &mut self.streaming {
            let before = streaming.effective_upload_allowance();
            streaming.host_upload_allowance = allowance;
            streaming.wake_increased_upload_allowance(before);
        }
    }

    /// Services the attached stream without waiting on a source or the GPU.
    pub fn service_streaming(
        &mut self,
        scene: &Scene,
        max_events: u32,
        max_bytes: u64,
    ) -> ServiceReport {
        self.service_streaming_work(scene, max_events, max_bytes).0
    }

    pub(crate) fn service_streaming_work(
        &mut self,
        scene: &Scene,
        max_events: u32,
        max_bytes: u64,
    ) -> (ServiceReport, bool) {
        let invalidated = self.validate_stream_bindings(scene);
        let more_view = max_events != 0 && self.advance_cooked_coverage(scene);
        let retry_bake = max_events != 0 && self.retry_cooked_bake(scene);
        let max_extent = self
            .device
            .as_ref()
            .map_or(0, |device| device.limits().max_texture_dimension_2d);
        let Some(streaming) = &mut self.streaming else {
            return (ServiceReport::default(), false);
        };
        streaming.cancel_stale_uploads();
        let discarded = streaming.discard_resolved_uploads();
        if streaming.capacity_block.as_ref().is_some_and(|block| {
            block.view.scene != scene.id()
                || block.view.revision != scene.revision()
                || block.view.generation != self.device_generation
                || block.view.settings != self.settings
        }) {
            streaming.capacity_block = None;
        }
        let effective_grant = streaming.effective_upload_allowance();
        let receipt_available = !streaming.upload_capacity_blocked();
        let mut report = if let Some(runtime) = streaming
            .cooked
            .as_mut()
            .and_then(|cooked| cooked.runtime.as_mut())
        {
            runtime.set_upload_allowance(effective_grant);
            runtime.set_receipt_available(receipt_available);
            if max_events != 0 {
                let demand = baked_environment_demand(scene, runtime, max_extent);
                runtime.set_environment(&streaming.session, demand);
            }
            streaming
                .session
                .service_with_pages(max_events, max_bytes, runtime)
        } else {
            streaming.session.service(max_events, max_bytes)
        };
        report.changed = invalidated
            || retry_bake
            || streaming.has_deferred_uploads()
            || streaming.has_ready_uploads()
            || streaming.texture_needs_paint()
            || streaming.buffer_needs_paint();
        let more_view = more_view
            || (max_events != 0
                && streaming.cooked.as_ref().is_some_and(|cooked| {
                    cooked
                        .runtime
                        .as_ref()
                        .is_some_and(|runtime| cooked.views.coverage_revision_changed(runtime))
                }));
        let coverage_only = more_view && !report.more && !report.changed;
        report.more |= more_view;
        if discarded {
            self.prune_stream_materials();
        }
        (report, coverage_only)
    }

    /// Reserves the padded GPU destination of an offscreen readback before its creation.
    pub(crate) fn prepare_stream_readback(
        &mut self,
        padded_bytes: u64,
    ) -> Result<Option<(FrameUses, PendingResource)>, SessionError> {
        let Some(streaming) = &mut self.streaming else {
            return Ok(None);
        };
        streaming
            .session
            .begin_readback(self.device_generation, padded_bytes)
            .map(Some)
    }

    /// Returns stream accounting if a session is attached.
    pub fn streaming_stats(&self) -> Option<SessionStats> {
        self.streaming
            .as_ref()
            .map(|streaming| streaming.session.stats())
    }

    /// Drops opted-in residency to the requested logical GPU byte limit when possible.
    ///
    /// Returns the logical bytes evicted. The fallback is drawn on the next frame. In-flight
    /// resources remain charged until their actual completion.
    pub fn trim_streaming(&mut self, target_bytes: u64) -> u64 {
        let Some(streaming) = &mut self.streaming else {
            return 0;
        };
        let removed = streaming.trim_gpu(target_bytes);
        if removed != 0 {
            streaming.prune_evicted();
            streaming.cancel_stale_uploads();
            if self
                .cooked_environment
                .as_ref()
                .is_some_and(|state| state.pending.is_some())
            {
                if let Some(pending) = &mut streaming.pending {
                    pending.cancel_uploads();
                }
                self.discard_cooked_bake();
            }
            self.prune_stream_materials();
        }
        removed
    }

    /// Claims the last frame's receipt just before the host flushes its uploads.
    ///
    /// An error requires dropping the recorded commands and discarding the obsolete uploads.
    pub fn take_stream_receipt(
        &mut self,
        scene: &Scene,
    ) -> Result<Option<StreamFrameReceipt>, RenderError> {
        self.validate_stream_bindings(scene);
        if !self.pending_cooked_bake_current(scene) {
            self.discard_cooked_bake();
            if let Some(pending) = self
                .streaming
                .as_mut()
                .and_then(|streaming| streaming.pending.as_mut())
            {
                pending.cancel_uploads();
            }
            return Err(stream_error(SessionError::StaleTarget));
        }
        let Some(streaming) = &mut self.streaming else {
            return Ok(None);
        };
        let Some(pending) = &streaming.pending else {
            return Ok(None);
        };
        if !pending.can_admit(streaming) {
            return Err(stream_error(SessionError::StaleTarget));
        }
        streaming
            .pending
            .take()
            .map(EncodedStream::into_receipt)
            .transpose()
            .map_err(stream_error)
    }

    /// Publishes exact stream candidates after actual backend submission.
    pub fn publish_stream_frame(
        &mut self,
        scene: &Scene,
        submitted: &mut SubmittedFrame,
    ) -> Result<usize, SessionError> {
        self.validate_stream_bindings(scene);
        let Some(streaming) = &mut self.streaming else {
            return Err(SessionError::HostNotAttached);
        };
        let owner = streaming.session.owner();
        if submitted.id().owner != owner {
            return Err(SessionError::WrongOwner);
        }
        let count = streaming.session.publish_buffers(submitted, |target| {
            current(scene, target, self.device_generation)
        })?;
        if count != 0 && streaming.texture_runtime().is_some() {
            // An upload-only buffer was not selected in its producer frame.
            // Repaint once after publication, even if the CPU broker is idle.
            streaming.buffer_paint_pending |= streaming.bindings.iter().any(|(handle, binding)| {
                streaming
                    .session
                    .buffer_resident(binding.target)
                    .is_some_and(|lease| {
                        streaming
                            .selected
                            .get(handle)
                            .is_none_or(|mirror| mirror.lease.id() != lease.id())
                    })
            });
        }
        let Some(cooked) = &mut streaming.cooked else {
            return Ok(count);
        };
        let Some(runtime) = &mut cooked.runtime else {
            return Ok(count);
        };
        if streaming.session.device_generation() != Some(submitted.id().device_generation)
            || submitted.id().device_generation != self.device_generation
        {
            return Ok(count);
        }
        let mut count = count;
        let clock = streaming.session.tick_use_clock();
        for candidate in submitted.take_textures(owner)? {
            let intent = candidate.intent();
            let handle = texture_handle(intent);
            if !texture_is_live(scene, intent, self.device_generation) {
                continue;
            }
            let Some(proposal) = cooked.proposals.get(&handle) else {
                continue;
            };
            if candidate.lease().id() != proposal.id
                || !std::sync::Arc::ptr_eq(intent, &proposal.intent)
            {
                continue;
            }
            let epoch = proposal.epoch;
            cooked.proposals.remove(&handle);
            if runtime.publish(candidate, epoch, clock) {
                count += 1;
            }
        }
        for id in submitted.take_visible_textures(owner)? {
            runtime.mark_visible(id, clock);
        }
        for (target, id) in submitted.take_visible_buffers(owner)? {
            streaming.session.note_buffer_use(target, id, clock);
        }
        if runtime.runnable() || streaming.buffer_paint_pending {
            streaming.session.notify_service();
        }
        self.publish_cooked_bake(scene, submitted.id());
        Ok(count)
    }

    pub(super) fn invalidate_stream_device(&mut self) {
        if let Some(streaming) = &mut self.streaming {
            if let Some(cooked) = &mut streaming.cooked {
                if let Some(runtime) = &mut cooked.runtime {
                    runtime.invalidate(&streaming.session);
                }
                cooked.suspend();
            }
            streaming.session.retain_buffers(|_| false);
            streaming.bindings.clear();
            streaming.selected.clear();
            streaming.capacity_block = None;
            streaming.buffer_paint_pending = false;
            streaming.recording = None;
            streaming.pending = None;
        }
    }

    fn validate_stream_bindings(&mut self, scene: &Scene) -> bool {
        let Some(streaming) = &mut self.streaming else {
            return false;
        };
        let removed = streaming
            .session
            .retain_buffers(|binding| current(scene, binding, self.device_generation));
        if removed == 0 && streaming.cooked.is_none() {
            return false;
        }
        let mut rebind_error = None;
        let mut texture_changed = false;
        if let Some(cooked) = &mut streaming.cooked {
            cooked
                .installs
                .retain(|instance| scene.cooked_install(instance).is_ok());
            if cooked
                .scene_id
                .is_some_and(|previous| previous != scene.id())
                || cooked.installs.is_empty()
            {
                cooked.views.release();
            }
            if let Some(runtime) = &mut cooked.runtime {
                cooked.scene_id = Some(scene.id());
                texture_changed =
                    runtime.validate(&streaming.session, scene, self.device_generation);
                if std::mem::take(&mut cooked.needs_rebind) {
                    for instance in &cooked.installs {
                        let result =
                            cooked
                                .views
                                .allocate(runtime, &streaming.session)
                                .and_then(|()| {
                                    runtime.bind_cooked(&streaming.session, scene, instance)
                                });
                        if let Err(error) = result {
                            rebind_error = Some(error);
                        }
                    }
                }
            }
        }
        if removed != 0 {
            streaming
                .bindings
                .retain(|_, binding| current(scene, binding.target, self.device_generation));
            streaming.prune_unbound();
        }
        streaming.cancel_stale_uploads();
        if removed != 0 || texture_changed {
            streaming.capacity_block = None;
            streaming.prune_texture_selections();
            self.prune_stream_materials();
        }
        if let Some(error) = rebind_error {
            self.record(RenderError::ResourceUnavailable(format!(
                "cooked texture rebind: {error}"
            )));
        }
        removed != 0 || texture_changed
    }

    fn prune_stream_materials(&mut self) {
        if let Some(streaming) = &self.streaming {
            self.mirrors.clear_stream_materials_with_textures(
                |pin| {
                    streaming
                        .selected
                        .get(&pin.handle)
                        .is_some_and(|mirror| mirror.lease.id() == pin.lease.id())
                },
                |pin| {
                    streaming
                        .cooked
                        .as_ref()
                        .and_then(|cooked| cooked.selection.get(&pin.handle))
                        .is_some_and(|&(id, epoch)| id == pin.lease.id() && epoch == pin.epoch)
                },
            );
        }
    }

    pub(super) fn begin_stream_recording<'a>(
        &mut self,
        scene: &Scene,
        device: &wgpu::Device,
        uploads: &mut UploadQueue,
        readback: Option<(FrameUses, &'a ResidentLease)>,
        view: ReceiptView,
    ) -> Result<Option<&'a ResidentLease>, RenderError> {
        self.validate_stream_bindings(scene);
        let discarded = self
            .streaming
            .as_deref_mut()
            .is_some_and(Streaming::discard_resolved_uploads);
        if discarded {
            self.prune_stream_materials();
        }
        let (Some(streaming), Some(batch)) = (&mut self.streaming, &self.pending) else {
            return if readback.is_some() {
                Err(stream_error(SessionError::HostNotAttached))
            } else {
                Ok(None)
            };
        };
        if streaming
            .capacity_block
            .as_ref()
            .is_some_and(|block| block.view != view)
        {
            streaming.capacity_block = None;
        }
        if let Some((frame, lease)) = &readback {
            let id = frame.id();
            let lease = lease.id();
            if id.owner != streaming.session.owner() || lease.owner != id.owner {
                return Err(stream_error(SessionError::WrongOwner));
            }
            if id.device_generation != self.device_generation
                || lease.device_generation != self.device_generation
                || streaming.session.device_generation() != Some(self.device_generation)
            {
                return Err(stream_error(SessionError::WrongDevice));
            }
        }
        if let Some(cooked) = &streaming.cooked {
            if cooked.runtime.is_some() && !cooked.matches(device, self.device_generation) {
                return Err(stream_error(SessionError::WrongDevice));
            }
        }
        let (supplied, readback) = readback.unzip();
        let environment_reads = self
            .environment
            .as_ref()
            .is_some_and(|baked| baked.is_cooked())
            && scene.environment().is_some();
        let recording = streaming
            .begin(
                device,
                uploads,
                &batch.ticket,
                self.device_generation,
                supplied,
                environment_reads,
            )
            .map_err(stream_error)?;
        streaming.recording = recording;
        self.sync_stream_selections()?;
        Ok(readback)
    }

    fn sync_stream_selections(&mut self) -> Result<(), RenderError> {
        let streaming = self
            .streaming
            .as_mut()
            .ok_or_else(|| stream_error(SessionError::HostNotAttached))?;
        let recording = streaming.recording.take();
        let chosen = recording.as_ref().map(Recording::selected);
        let old_len = streaming.selected.len();
        streaming.selected.retain(|handle, mirror| {
            chosen
                .and_then(|chosen| chosen.get(handle))
                .is_some_and(|selection| selection.id() == mirror.lease.id())
        });
        let dropped = streaming.selected.len() != old_len;
        if let Some(chosen) = chosen {
            for (&handle, selection) in chosen {
                use std::collections::btree_map::Entry;
                if let Entry::Vacant(entry) = streaming.selected.entry(handle) {
                    self.next_epoch += 1;
                    entry.insert(selection.mirror(self.next_epoch).map_err(stream_error)?);
                }
            }
        }
        if dropped || streaming.selected.len() != old_len {
            streaming.selection_revision += 1;
        }
        streaming
            .update_texture_choices(recording.as_ref())
            .map_err(stream_error)?;
        streaming.recording = recording;
        Ok(())
    }

    pub(super) fn needs_stream_read_plan(&self) -> bool {
        self.streaming
            .as_ref()
            .and_then(|streaming| streaming.recording.as_ref())
            .is_some_and(|recording| recording.capacity_pending)
    }

    pub(super) fn admit_stream_uploads(
        &mut self,
        device: &wgpu::Device,
        uploads: &mut UploadQueue,
        reads: &mut DrawReads,
        view: ReceiptView,
    ) -> Result<bool, RenderError> {
        let (Some(streaming), Some(batch)) = (&mut self.streaming, &self.pending) else {
            return Ok(false);
        };
        let mut recording = streaming
            .recording
            .take()
            .ok_or_else(|| stream_error(SessionError::FrameState))?;
        let result = (|| {
            let carried = !recording.uploads.is_empty();
            let changed = reads.fit_baseline(&mut recording);
            let write_capacity = match &changed {
                Ok(_) => reads.check_write(&recording),
                Err(SessionError::Capacity) => Err(SessionError::Capacity),
                Err(_) => return changed,
            };
            let blocked = matches!(write_capacity, Err(SessionError::Capacity));
            if blocked && !carried {
                streaming.block_stream_uploads(view);
            } else {
                streaming.capacity_block = None;
            }
            let changed = changed?;
            if blocked {
                return Ok(changed);
            }
            write_capacity?;
            let staged = streaming.stage_uploads(
                device,
                uploads,
                &batch.ticket,
                &mut recording,
                Some(reads),
            )?;
            Ok(changed || staged)
        })();
        streaming.recording = Some(recording);
        let changed = result.map_err(stream_error)?;
        if changed {
            self.sync_stream_selections()?;
        }
        Ok(changed)
    }

    pub(super) fn verify_stream_read_plan(
        &mut self,
        reads: &DrawReads,
        view: ReceiptView,
    ) -> Result<(), RenderError> {
        let Some(streaming) = &mut self.streaming else {
            return Ok(());
        };
        let Some(recording) = &mut streaming.recording else {
            return Ok(());
        };
        let result = reads.check(recording);
        if matches!(result, Err(SessionError::Capacity)) {
            streaming.block_stream_uploads(view);
        } else if result.is_ok() {
            recording.draw_footprint = Some(reads.material_footprint());
        }
        result.map_err(stream_error)
    }

    pub(super) fn plan_stream_material_reads(
        &self,
        scene: &Scene,
        material: MaterialHandle,
        gpu: &MaterialGpu,
        pass: DrawPass,
        reads: &mut DrawReads,
        supports_emissive: bool,
    ) {
        let Some(streaming) = &self.streaming else {
            return;
        };
        if let MaterialBindings::Streamed(groups) = gpu.bindings() {
            for pin in groups.pins.iter().flatten() {
                reads.note(BindingRead::Buffer(pin.handle), pass, true);
            }
            for pin in groups.textures.iter().flatten() {
                reads.note(BindingRead::Texture(pin.handle), pass, true);
            }
        }

        let Some(entry) = scene.materials.get(material.index(), material.generation()) else {
            return;
        };
        if entry.material.raw_bind_group.is_none() {
            for &handle in &entry.material.buffers {
                if streaming.bindings.contains_key(&handle) {
                    reads.note(BindingRead::Buffer(handle), pass, false);
                }
            }
        }

        if matches!(
            gpu.shader,
            crate::ShaderHandle::PBR | crate::ShaderHandle::UNLIT
        ) {
            let Some(runtime) = streaming.texture_runtime() else {
                return;
            };
            for (slot, binding) in cooked::cooked_material_slots(scene, material)
                .iter()
                .enumerate()
            {
                if slot == 4 && !supports_emissive {
                    continue;
                }
                if let Some((texture, _)) = binding {
                    if runtime.has_coverage_binding(*texture) {
                        reads.note(BindingRead::Texture(*texture), pass, false);
                    }
                }
            }
        }
    }

    pub(super) fn finish_stream_recording(
        &mut self,
        readback: Option<&ResidentLease>,
    ) -> Result<(), RenderError> {
        let (Some(streaming), Some(batch)) = (&mut self.streaming, &self.pending) else {
            return Ok(());
        };
        if let Some(lease) = readback {
            let recording = streaming
                .recording
                .as_mut()
                .ok_or_else(|| stream_error(SessionError::FrameState))?;
            recording.record_readback(lease).map_err(stream_error)?;
        }
        if let Some(recording) = streaming.recording.take() {
            let totals = streaming
                .cooked
                .as_ref()
                .map(|cooked| cooked.uploads.clone());
            match recording.seal(batch.ticket.clone(), totals) {
                Ok(pending) => {
                    if let (Some(cooked), Some(pending)) = (&mut streaming.cooked, &pending) {
                        cooked.proposals.extend(
                            pending.texture_uploads().map(|identity| {
                                (texture_handle(&identity.intent), identity.clone())
                            }),
                        );
                    }
                    streaming.pending = pending;
                }
                Err(error) => {
                    // A concurrent device close can reject seal after readback was recorded.
                    // Keep published session residents, but discard renderer-local selections.
                    streaming.retain_selected(|_, _| false);
                    streaming.clear_texture_choices();
                    self.prune_stream_materials();
                    return Err(stream_error(error));
                }
            }
        }
        streaming.buffer_paint_pending = false;
        Ok(())
    }

    pub(super) fn defer_stream_recording(&mut self) {
        if let Some(streaming) = &mut self.streaming {
            streaming.pending = streaming
                .pending
                .take()
                .and_then(EncodedStream::keep_uploads);
        }
    }

    pub(super) fn abandon_stream_recording(&mut self) {
        if let Some(streaming) = &mut self.streaming {
            if let Some(recording) = streaming.recording.take() {
                streaming.forget_upload_selections(recording.upload_bindings());
                streaming.forget_texture_uploads(recording.texture_uploads());
                streaming.clear_texture_choices();
                self.prune_stream_materials();
            }
        }
    }

    pub(super) fn stream_epoch(&self) -> u64 {
        self.streaming
            .as_ref()
            .map_or(0, |streaming| streaming.selection_revision)
    }

    // The extension API keeps its current Scene fallback view. Material draws are the consumer
    // opting into streamed leases and can report every actual use to the host receipt.
    pub(super) fn material_buffer(
        &self,
        handle: BufferHandle,
    ) -> Option<(&BufferMirror, Option<&ResidentLease>)> {
        if let Some(selected) = self
            .streaming
            .as_ref()
            .and_then(|streaming| streaming.selected.get(&handle))
        {
            return Some((&selected.mirror, Some(&selected.lease)));
        }
        lookup(
            &self.mirrors.buffers,
            handle.index(),
            handle.generation(),
            |m| m.generation,
        )
        .map(|mirror| (mirror, None))
    }
}

fn baked_environment_demand(
    scene: &Scene,
    runtime: &TextureRuntime,
    max_extent: u32,
) -> Option<(crate::TextureHandle, u32)> {
    use crate::scene::EnvironmentSource;
    use crate::streaming::manifest::TextureRole;
    let environment = scene.environment()?;
    let EnvironmentSource::Equirect(handle) = environment.source else {
        return None;
    };
    let binding = scene.cooked_texture(handle)?;
    let metadata = &binding.asset.manifest().textures[binding.index as usize];
    if metadata.role != TextureRole::EnvironmentHdr
        || metadata.environment_sh.is_none()
        || (!environment.skybox && environment.intensity <= 0.0)
        || max_extent == 0
    {
        return None;
    }
    let width = runtime
        .resident_info(handle)
        .and_then(|info| info.image)
        .map_or(metadata.target_dimensions[0], |image| {
            image.variant_dimensions[0]
        });
    let texels = environment
        .cube_size
        .min(max_extent)
        .saturating_mul(4)
        .max(1);
    let base = (width / texels).checked_ilog2().unwrap_or(0);
    Some((handle, base))
}

impl Streaming {
    fn texture_runtime(&self) -> Option<&TextureRuntime> {
        self.cooked.as_ref()?.runtime.as_ref()
    }

    fn update_texture_choices(
        &mut self,
        recording: Option<&Recording>,
    ) -> Result<(), SessionError> {
        let Some(cooked) = &mut self.cooked else {
            return Ok(());
        };
        let picked = recording.map(Recording::selected_textures);
        let previous_len = cooked.selection.len();
        cooked.selection.retain(|handle, identity| {
            picked
                .and_then(|picked| picked.get(handle))
                .is_some_and(|selection| {
                    *identity == (selection.identity.id, selection.identity.epoch)
                })
        });
        let mut changed = cooked.selection.len() != previous_len;
        if let Some(picked) = picked {
            for (&handle, selection) in picked {
                let identity = &selection.identity;
                changed |= cooked
                    .selection
                    .insert(handle, (identity.id, identity.epoch))
                    .is_none();
            }
        }
        if changed {
            self.selection_revision = self
                .selection_revision
                .checked_add(1)
                .ok_or(SessionError::IdentityExhausted)?;
        }
        if let Some(runtime) = &cooked.runtime {
            cooked.recorded_revision = runtime.selection_revision();
        }
        Ok(())
    }

    fn clear_texture_choices(&mut self) -> bool {
        let Some(cooked) = &mut self.cooked else {
            return false;
        };
        let changed = !cooked.selection.is_empty();
        cooked.selection.clear();
        if changed {
            self.selection_revision = self.selection_revision.saturating_add(1);
        }
        changed
    }

    fn forget_texture_uploads<'a>(
        &mut self,
        uploads: impl IntoIterator<Item = &'a cooked::TextureIdentity>,
    ) {
        if let Some(cooked) = &mut self.cooked {
            for upload in uploads {
                let handle = texture_handle(&upload.intent);
                if cooked
                    .proposals
                    .get(&handle)
                    .is_some_and(|proposal| proposal.id == upload.id)
                {
                    cooked.proposals.remove(&handle);
                }
            }
        }
    }

    fn prune_texture_selections(&mut self) {
        let Some(cooked) = &mut self.cooked else {
            return;
        };
        let Some(runtime) = &cooked.runtime else {
            return;
        };
        let before = cooked.selection.len();
        cooked
            .proposals
            .retain(|_, selection| selection.current(runtime));
        cooked.selection.retain(|&handle, &mut (id, epoch)| {
            runtime
                .resident(handle)
                .is_some_and(|resident| resident.lease.id() == id && resident.epoch == epoch)
                || cooked
                    .proposals
                    .get(&handle)
                    .is_some_and(|proposal| proposal.id == id && proposal.epoch == epoch)
        });
        if before != cooked.selection.len() {
            self.selection_revision = self.selection_revision.saturating_add(1);
        }
    }

    fn buffer_needs_paint(&self) -> bool {
        self.buffer_paint_pending
            && self
                .cooked
                .as_ref()
                .is_some_and(|cooked| self.session.texture_frame_available(cooked.generation))
    }

    fn texture_needs_paint(&self) -> bool {
        let Some(cooked) = &self.cooked else {
            return false;
        };
        cooked.runtime.as_ref().is_some_and(|runtime| {
            runtime.selection_revision() != cooked.recorded_revision
                && self.session.texture_frame_available(cooked.generation)
        })
    }

    fn trim_gpu(&mut self, target_bytes: u64) -> u64 {
        let Some(runtime) = self
            .cooked
            .as_mut()
            .and_then(|cooked| cooked.runtime.as_mut())
        else {
            return self.session.trim_gpu(target_bytes);
        };
        let mut total = self
            .session
            .logical_buffer_bytes()
            .saturating_add(runtime.trim_logical_bytes());
        let original = total;
        while total > target_bytes {
            let buffer = self.session.oldest_idle_buffer();
            let texture = runtime
                .oldest_idle(&self.session)
                .map(|(clock, handle)| (clock, handle, false))
                .or_else(|| {
                    runtime
                        .oldest_idle_for_trim(&self.session, true)
                        .map(|(clock, handle)| (clock, handle, true))
                });
            let evicted = match (buffer, texture) {
                (Some((clock, buffer)), Some((texture_clock, _, _))) if clock <= texture_clock => {
                    self.session.evict_idle_buffer(buffer) != 0
                }
                (_, Some((_, handle, force))) => runtime.trim_one(&self.session, handle, force),
                (Some((_, buffer)), None) => self.session.evict_idle_buffer(buffer) != 0,
                (None, None) => false,
            };
            if !evicted {
                break;
            }
            let remaining = self
                .session
                .logical_buffer_bytes()
                .saturating_add(runtime.trim_logical_bytes());
            if remaining >= total {
                break;
            }
            total = remaining;
        }
        if total < original {
            self.prune_texture_selections();
        }
        original - total
    }

    pub(super) fn queue_texture_pin(
        &mut self,
        used: &mut PassPins,
        pin: &TexturePin,
    ) -> Result<(), RenderError> {
        self.recording
            .as_mut()
            .ok_or_else(|| stream_error(SessionError::FrameState))?
            .queue_texture(used, pin)
            .map_err(stream_error)
    }

    pub(super) fn record_pass_pins(
        &mut self,
        used: &PassPins,
        main_color: bool,
        environment: Option<EnvironmentRead<'_>>,
    ) -> Result<(), RenderError> {
        if used.buffers.is_empty() && used.textures.is_empty() && environment.is_none() {
            return Ok(());
        }
        self.recording
            .as_mut()
            .ok_or_else(|| stream_error(SessionError::FrameState))?
            .record_pins(&used.buffers, &used.textures, main_color, environment)
            .map_err(stream_error)
    }

    fn prune_unbound(&mut self) {
        let old = self.selected.len();
        self.selected
            .retain(|handle, _| self.bindings.contains_key(handle));
        self.selection_revision += u64::from(old != self.selected.len());
    }

    fn prune_evicted(&mut self) {
        for binding in self.bindings.values_mut() {
            binding.evicted =
                self.session.buffer_status(binding.target) == Some(BufferStatus::Evicted);
        }
        let old = self.selected.len();
        self.selected.retain(|handle, _| {
            self.bindings
                .get(handle)
                .is_some_and(|binding| !binding.evicted)
        });
        self.selection_revision += u64::from(old != self.selected.len());
    }

    fn retain_selected(&mut self, mut keep: impl FnMut(BufferHandle, &StreamMirror) -> bool) {
        let old = self.selected.len();
        self.selected.retain(|&handle, mirror| keep(handle, mirror));
        self.selection_revision += u64::from(old != self.selected.len());
    }

    fn forget_upload_selections(&mut self, bindings: impl IntoIterator<Item = Binding>) -> bool {
        let old = self.selected.len();
        for binding in bindings {
            self.selected.remove(&binding.handle());
        }
        let removed = old != self.selected.len();
        self.selection_revision += u64::from(removed);
        removed
    }

    fn cancel_stale_uploads(&mut self) {
        if self
            .pending
            .as_ref()
            .is_some_and(|pending| !pending.uploads_current(self))
        {
            if let Some(mut pending) = self.pending.take() {
                self.forget_texture_uploads(pending.texture_uploads());
                pending.cancel_uploads();
                self.pending = Some(pending);
            }
            self.prune_texture_selections();
        }
    }

    fn discard_resolved_uploads(&mut self) -> bool {
        let discard = self.pending.as_ref().is_some_and(|pending| {
            pending.batch_state() != BatchState::Pending && !pending.can_reopen(self)
        });
        if discard {
            if let Some(pending) = self.pending.take() {
                let buffers = self.forget_upload_selections(pending.upload_bindings());
                self.forget_texture_uploads(pending.texture_uploads());
                let textures = self.clear_texture_choices();
                return buffers || textures;
            }
        }
        false
    }

    fn has_deferred_uploads(&self) -> bool {
        self.pending
            .as_ref()
            .is_some_and(|pending| pending.can_reopen(self))
    }

    fn effective_upload_allowance(&self) -> u64 {
        self.caller_upload_allowance
            .unwrap_or(u64::MAX)
            .min(self.host_upload_allowance.unwrap_or(u64::MAX))
    }

    fn wake_increased_upload_allowance(&self, before: u64) {
        if self.texture_runtime().is_some() && self.effective_upload_allowance() > before {
            self.session.notify_service();
        }
    }

    fn upload_capacity_blocked(&self) -> bool {
        self.capacity_block.as_ref().is_some_and(|block| {
            self.texture_runtime().is_some_and(|runtime| {
                runtime.selection_revision() == block.texture_revision
                    && self.session.resident_epoch() == block.buffer_epoch
            })
        })
    }

    fn block_stream_uploads(&mut self, view: ReceiptView) {
        let grant = self.effective_upload_allowance();
        let Some(runtime) = self
            .cooked
            .as_mut()
            .and_then(|cooked| cooked.runtime.as_mut())
        else {
            return;
        };
        runtime.set_receipt_available(false);
        self.capacity_block = Some(CapacityBlock {
            view,
            texture_revision: runtime.selection_revision(),
            buffer_epoch: self.session.resident_epoch(),
        });
        let mut after = None;
        while let Some(chain) = runtime.next_ready_after(after, None) {
            let intent = chain.intent.clone();
            let handle = texture_handle(&intent);
            after = Some((runtime.resident(handle).is_some(), handle));
            if intent.bytes() <= grant {
                runtime.reject(&intent, Rejection::Capacity);
            }
        }
    }

    fn has_ready_uploads(&self) -> bool {
        if self.upload_capacity_blocked() {
            return false;
        }
        let available = self.effective_upload_allowance();
        let buffers = self.bindings.values().any(|binding| {
            binding.target.size <= available && self.session.buffer_may_prepare(binding.target)
        });
        buffers | self.has_ready_textures()
    }

    fn has_ready_textures(&self) -> bool {
        if self.upload_capacity_blocked() {
            return false;
        }
        let Some(runtime) = self.texture_runtime() else {
            return false;
        };
        let _ = self.session.texture_wait(TextureWait::Frame, None);
        let available = self.effective_upload_allowance();
        let mut textures = false;
        for chain in runtime.ready() {
            let intent = &chain.intent;
            if intent.bytes() <= available {
                textures |= self.session.texture_may_prepare(intent);
            }
        }
        textures
    }

    pub(super) fn queue_draw_pins<'a>(
        &mut self,
        used: &mut Vec<BufferHandle>,
        pins: impl Iterator<Item = &'a BufferPin>,
    ) -> Result<(), RenderError> {
        let recording = self
            .recording
            .as_mut()
            .ok_or_else(|| stream_error(SessionError::FrameState))?;
        for pin in pins {
            recording.queue_draw_pin(used, pin).map_err(stream_error)?;
        }
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn record_draws(&mut self, handles: &[BufferHandle]) -> Result<(), RenderError> {
        if handles.is_empty() {
            return Ok(());
        }
        self.recording
            .as_mut()
            .ok_or_else(|| stream_error(SessionError::FrameState))?
            .record_pins(handles, &[], true, None)
            .map_err(stream_error)
    }
}

impl Reselection {
    fn mirror(&self, epoch: u64) -> Result<StreamMirror, SessionError> {
        let target = self.binding.target;
        let buffer = self
            .lease
            .downcast_resource::<wgpu::Buffer>()
            .ok_or(SessionError::InvalidResource)?
            .clone();
        Ok(StreamMirror {
            lease: self.lease.clone(),
            mirror: BufferMirror {
                generation: target.generation,
                revision: target.logical_revision,
                write_revision: target.logical_revision,
                epoch,
                created_batch: 0,
                patched_batch: 0,
                buffer,
            },
        })
    }
}
