//! Preparation for new and carried streamed uploads.

use std::collections::BTreeMap;
use std::ops::Bound::{Excluded, Unbounded};
use std::sync::{Arc, Weak};

use super::super::Binding;
use super::super::cooked::{PhysicalTexture, TextureSelection, texture_handle};
use super::admission::{BindingRead, DrawReads, Selection};
use super::{
    Bindings, EncodedStream, Recording, Reselection, StagedUpload, Streaming, UploadBinding,
};
use crate::handle::{BufferHandle, TextureHandle};
use crate::renderer::shared::create_buffer;
use crate::streaming::Reservation;
#[cfg(test)]
use crate::streaming::geometry::MAX_GEOMETRY_BATCH;
use crate::streaming::geometry::{GeometryFailure, GeometryRuntime, MAX_DENSE_GEOMETRY_UPLOADS};
use crate::streaming::session::{
    ExecutionLane, FrameUses, GeometryIntent, GeometryProposalWitness, GeometrySlab, PassId, Phase,
    SessionError, StreamSession, TextureIntent, TextureWait, Usage,
};
use crate::streaming::texture::{ReadyChain, Rejection, TextureRuntime};
use crate::upload::{Batch, StreamMipCopy, UploadQueue};

#[derive(Clone, Copy, Default)]
enum Family {
    #[default]
    Buffer,
    Texture,
    Geometry,
}

impl Family {
    fn order(self) -> [Self; 3] {
        match self {
            Self::Buffer => [Self::Buffer, Self::Texture, Self::Geometry],
            Self::Texture => [Self::Texture, Self::Geometry, Self::Buffer],
            Self::Geometry => [Self::Geometry, Self::Buffer, Self::Texture],
        }
    }

    fn next(self) -> Self {
        self.order()[1]
    }
}

#[derive(Default)]
pub(in crate::renderer::streaming) struct AdmissionCursor {
    buffer: Option<BufferHandle>,
    texture: Option<TextureHandle>,
    texture_first: bool,
    next_family: Family,
    geometry_owed: Option<Weak<GeometryIntent>>,
    geometry_last: Option<Weak<GeometryIntent>>,
    pub(in crate::renderer::streaming) visibility_enabled: bool,
}

#[cfg(test)]
impl AdmissionCursor {
    pub(in crate::renderer::streaming) fn set_last_geometry(
        &mut self,
        intent: &Arc<GeometryIntent>,
    ) {
        self.geometry_last = Some(Arc::downgrade(intent));
    }
}

struct GeometryPayload {
    bytes: Vec<u8>,
    reservation: Reservation,
}

struct Staging<'a> {
    device: &'a wgpu::Device,
    uploads: &'a mut UploadQueue,
    batch: &'a Arc<Batch>,
    session: &'a mut StreamSession,
    remaining: u64,
}

impl Streaming {
    #[allow(clippy::too_many_arguments)]
    pub(in crate::renderer::streaming) fn begin(
        &mut self,
        device: &wgpu::Device,
        uploads: &mut UploadQueue,
        batch: &Arc<Batch>,
        generation: u64,
        supplied: Option<FrameUses>,
        environment_reads: bool,
        shadow_mask_reads: bool,
    ) -> Result<Option<Recording>, SessionError> {
        let reuse = self.has_deferred_uploads();
        if supplied.is_some() && reuse {
            return Err(SessionError::FrameState);
        }
        let deferred = self
            .pending
            .take()
            .filter(|_| reuse)
            .and_then(EncodedStream::keep_uploads);
        let mut selected = BTreeMap::new();
        for (&handle, &binding) in &self.bindings {
            if let Some(lease) = self.session.buffer_resident(binding.target) {
                selected.insert(handle, Reselection::new(binding, lease));
            }
        }

        let mut textures = BTreeMap::new();
        if let Some(cooked) = &self.cooked
            && let Some(runtime) = &cooked.runtime
        {
            for texture in cooked
                .installs
                .iter()
                .flat_map(|instance| instance.textures())
            {
                let handle = texture.handle();
                if let Some(resident) = runtime.resident(handle) {
                    textures.insert(
                        handle,
                        TextureSelection::new(
                            resident.intent.clone(),
                            resident.lease.clone(),
                            resident.epoch,
                            Some(resident.draw_gate.clone()),
                        ),
                    );
                }
            }
        }
        let geometry_reads = self
            .geometry_runtime()
            .is_some_and(|runtime| !runtime.cut().is_empty());
        let readback = supplied.is_some();
        let (frame, carried) = if let Some(frame) = supplied {
            (frame, Vec::new())
        } else if let Some(deferred) = deferred {
            deferred.reopen()?
        } else if environment_reads
            || geometry_reads
            || !selected.is_empty()
            || !textures.is_empty()
            || self.has_ready_uploads()
        {
            let frame = match self.session.begin_frame(generation) {
                Ok(frame) => frame,
                Err(SessionError::Budget(_) | SessionError::Capacity)
                    if !environment_reads
                        && !geometry_reads
                        && selected.is_empty()
                        && textures.is_empty() =>
                {
                    return Ok(None);
                }
                Err(error) => return Err(error),
            };
            (frame, Vec::new())
        } else {
            return Ok(None);
        };

        let mut recording = Recording {
            uploads: carried,
            upload_remaining: self.effective_upload_allowance(),
            capacity_pending: false,
            draw_footprint: None,
            upload_pass: frame.deferred_passes().first().copied(),
            cluster_draw: None,
            frame,
            selected,
            drawn: BTreeMap::new(),
            textures,
            drawn_textures: BTreeMap::new(),
            draw_passes: Vec::new(),
            has_readback: false,
            track_buffer_uses: self.texture_runtime().is_some(),
        };
        recording.restore_carried()?;
        if geometry_reads || shadow_mask_reads {
            // Exact shadow layers and geometry share the late material admission plan.
            recording.capacity_pending = true;
            return Ok(Some(recording));
        }
        if let Some(cooked) = &self.cooked
            && let Some(runtime) = &cooked.runtime
        {
            // Three possible material passes, one upload pass, two baked
            // environment reads in the main pass, plus optional readback.
            let buffers = self.bindings.len();
            let textures = cooked.installs.iter().fold(0usize, |n, install| {
                n.saturating_add(install.textures().len())
            });
            let carried_geometry = recording.geometry_upload_count();
            let geometry_writes = cooked.geometry.as_deref().map_or(0, |geometry| {
                geometry
                    .upload_page_limit(carried_geometry)
                    .saturating_sub(carried_geometry)
            });
            let writes = buffers
                .saturating_add(
                    (runtime.max_candidates_per_frame() as usize)
                        .saturating_mul(1 + usize::from(runtime.mip_copy_enabled())),
                )
                .saturating_add(geometry_writes);
            let reads = buffers
                .saturating_add(textures)
                .saturating_mul(3)
                .saturating_add(2 + usize::from(readback));
            match recording.frame.check_capacity(
                3 + usize::from(readback) + usize::from(recording.upload_pass.is_none()),
                reads.saturating_add(writes),
            ) {
                Ok(()) => {}
                Err(SessionError::Capacity) => {
                    recording.capacity_pending = true;
                    return Ok(Some(recording));
                }
                Err(error) => return Err(error),
            }
        }
        self.stage_uploads(device, uploads, batch, &mut recording, None)?;
        Ok(Some(recording))
    }

    pub(in crate::renderer::streaming) fn stage_uploads(
        &mut self,
        device: &wgpu::Device,
        uploads: &mut UploadQueue,
        batch: &Arc<Batch>,
        recording: &mut Recording,
        reads: Option<&mut DrawReads>,
    ) -> Result<bool, SessionError> {
        let mut staging = Staging {
            device,
            uploads,
            batch,
            session: &mut self.session,
            remaining: recording.upload_remaining,
        };
        let mut changed = false;
        if let Some((runtime, geometry)) = self
            .cooked
            .as_mut()
            .and_then(|cooked| Some((cooked.runtime.as_mut()?, cooked.geometry.as_deref_mut())))
        {
            changed = stage_mixed(
                recording,
                &mut staging,
                runtime,
                geometry,
                &self.bindings,
                &mut self.admission,
                reads,
            )?;
        } else {
            for &binding in self.bindings.values() {
                changed |= recording.stage_buffer(&mut staging, binding, true)?;
            }
        }
        recording.upload_remaining = staging.remaining;
        Ok(changed)
    }
}

// Carrying a write spends capacity in the frame but no part of its new-byte grant.
fn stage_mixed(
    recording: &mut Recording,
    staging: &mut Staging<'_>,
    runtime: &mut TextureRuntime,
    mut geometry: Option<&mut GeometryRuntime>,
    bindings: &Bindings,
    cursor: &mut AdmissionCursor,
    mut reads: Option<&mut DrawReads>,
) -> Result<bool, SessionError> {
    staging.session.texture_wait(TextureWait::Upload, None)?;
    if geometry.is_some() {
        staging
            .session
            .texture_wait(TextureWait::GeometryUpload, None)?;
    }

    let previous = cursor.buffer;
    let mut buffer_work = bindings
        .range((previous.map_or(Unbounded, Excluded), Unbounded))
        .chain(
            bindings
                .range(..)
                .take_while(|&(&handle, _)| previous.is_some_and(|last| handle <= last)),
        );
    let start_texture = cursor.texture;
    let mut previous_texture = None;
    let mut texture_count = recording
        .uploads
        .iter()
        .filter(|upload| matches!(upload.binding, UploadBinding::Texture(_)))
        .count() as u32;
    let mut geometry_count = recording.geometry_upload_count();
    let geometry_limit = geometry
        .as_deref()
        .map_or(0, |runtime| runtime.upload_page_limit(geometry_count));
    let (geometry_batch, owed_first) = geometry_batch(
        geometry.as_deref(),
        &mut cursor.geometry_owed,
        cursor.geometry_last.as_ref(),
        staging.remaining,
        geometry_limit,
    );
    let mut geometry_work = geometry_batch.into_iter().flatten();
    let fresh_allowance = staging.remaining;
    let limit = runtime.max_candidates_per_frame();
    let use_limit = staging.session.stream_use_limit();
    let mut changed = false;
    let order = if owed_first && geometry_count < geometry_limit {
        Family::Geometry
    } else if geometry.is_some() {
        cursor.next_family
    } else {
        cursor.texture_first = !cursor.texture_first;
        if cursor.texture_first {
            Family::Texture
        } else {
            Family::Buffer
        }
    }
    .order();
    while staging.remaining != 0 && recording.uploads.len() < use_limit {
        let mut advanced = false;
        for family in order {
            if staging.remaining == 0 || recording.uploads.len() >= use_limit {
                break;
            }
            if let Some(plan) = reads.as_deref() {
                match plan.check_write(recording) {
                    Ok(()) => {}
                    Err(SessionError::Capacity) => return Ok(changed),
                    Err(error) => return Err(error),
                }
            }
            if matches!(family, Family::Texture) {
                if texture_count >= limit {
                    continue;
                }
                let Some(chain) = runtime.next_ready_after(previous_texture, start_texture) else {
                    continue;
                };
                let intent = chain.intent.clone();
                let upload_uses = 1 + usize::from(chain.copy_source.is_some());
                advanced = true;
                let handle = texture_handle(&intent);
                previous_texture = Some((runtime.resident(handle).is_some(), handle));
                let binding = BindingRead::Texture(handle);
                let Some(selection) = selection(reads.as_deref(), recording, binding, upload_uses)?
                else {
                    continue;
                };
                let draw = selection.draws();
                if recording.stage_texture(staging, runtime, &intent, draw)? {
                    texture_count += 1;
                    cursor.texture = Some(handle);
                    cursor.next_family = family.next();
                    changed |= draw;
                    if let Some(plan) = reads.as_deref_mut() {
                        plan.accept(binding, selection);
                    }
                }
            } else if matches!(family, Family::Geometry) {
                if geometry_count >= geometry_limit {
                    continue;
                }
                let Some(runtime) = geometry.as_deref_mut() else {
                    continue;
                };
                // Size and liveness checks do not spend this family's allocation
                // attempt. A short head cannot hand every grant to other families.
                let Some(intent) = geometry_work.by_ref().find(|intent| {
                    if !intent.current() {
                        clear_geometry_turn(&mut cursor.geometry_owed, intent);
                        return false;
                    }
                    if intent.bytes() > staging.remaining {
                        // An owed turn can jump the family rotation once.
                        // It cannot hand itself another turn before the other families run.
                        if !owed_first && intent.bytes() <= fresh_allowance {
                            cursor
                                .geometry_owed
                                .get_or_insert_with(|| Arc::downgrade(intent));
                        }
                        return false;
                    }
                    true
                }) else {
                    continue;
                };
                advanced = true;
                cursor.geometry_last = Some(Arc::downgrade(&intent));
                let proof = cursor.visibility_enabled;
                let slab = if staging.session.geometry_slab_batching() {
                    runtime.prepare_slab(staging.session, &intent, !proof, |bytes| {
                        let mut usage = wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::INDEX;
                        if bytes <= staging.device.limits().max_storage_buffer_binding_size {
                            usage |= wgpu::BufferUsages::STORAGE;
                        }
                        create_buffer(staging.device, "streamed geometry slab", bytes, usage)
                    })
                } else {
                    None
                };
                match recording.stage_geometry(staging, &intent, proof, slab, |witness| {
                    let (bytes, reservation) = runtime.take_upload(&intent, witness)?;
                    Ok(GeometryPayload { bytes, reservation })
                }) {
                    Ok(Some(_)) => {
                        geometry_count += 1;
                        clear_geometry_turn(&mut cursor.geometry_owed, &intent);
                        runtime.note_staged(intent.bytes());
                        cursor.next_family = family.next();
                    }
                    Ok(None) => {}
                    Err(SessionError::TooLarge) => {
                        clear_geometry_turn(&mut cursor.geometry_owed, &intent);
                        runtime.reject(&intent, GeometryFailure::UploadTooLarge);
                        staging.session.notify_service();
                    }
                    Err(error) => return Err(error),
                }
            } else if let Some((&handle, &binding)) = buffer_work.next() {
                advanced = true;
                let read = BindingRead::Buffer(handle);
                let Some(selection) = selection(reads.as_deref(), recording, read, 1)? else {
                    continue;
                };
                let draw = selection.draws();
                if recording.stage_buffer(staging, binding, draw)? {
                    cursor.buffer = Some(handle);
                    cursor.next_family = family.next();
                    changed |= draw;
                    if let Some(plan) = reads.as_deref_mut() {
                        plan.accept(read, selection);
                    }
                }
            }
        }
        if !advanced {
            break;
        }
    }
    Ok(changed)
}

fn geometry_batch(
    runtime: Option<&GeometryRuntime>,
    owed: &mut Option<Weak<GeometryIntent>>,
    last: Option<&Weak<GeometryIntent>>,
    remaining: u64,
    limit: usize,
) -> (
    [Option<Arc<GeometryIntent>>; MAX_DENSE_GEOMETRY_UPLOADS],
    bool,
) {
    let mut ready = runtime
        .into_iter()
        .flat_map(GeometryRuntime::ready)
        .cloned();
    let mut batch = std::array::from_fn(|_| None);
    let candidates = &mut batch[..limit];
    for (slot, intent) in candidates.iter_mut().zip(&mut ready) {
        *slot = Some(intent);
    }
    let owed_first = order_geometry_batch(candidates, owed, last, remaining);
    (batch, owed_first)
}

fn order_geometry_batch(
    batch: &mut [Option<Arc<GeometryIntent>>],
    owed: &mut Option<Weak<GeometryIntent>>,
    last: Option<&Weak<GeometryIntent>>,
    remaining: u64,
) -> bool {
    let first = owed.as_ref().and_then(Weak::upgrade).and_then(|intent| {
        let position = batch.iter().position(|entry| {
            entry
                .as_ref()
                .is_some_and(|entry| Arc::ptr_eq(entry, &intent))
        })?;
        Some((position, intent.bytes() <= remaining))
    });
    if let Some((position, true)) = first {
        batch.rotate_left(position);
        return true;
    }
    if first.is_none() {
        *owed = None;
    }
    if let Some(last) = last.and_then(Weak::upgrade)
        && let Some(position) = batch.iter().position(|entry| {
            entry
                .as_ref()
                .is_some_and(|entry| Arc::ptr_eq(entry, &last))
        })
    {
        batch.rotate_left((position + 1) % batch.len());
    }
    false
}

fn clear_geometry_turn(owed: &mut Option<Weak<GeometryIntent>>, intent: &Arc<GeometryIntent>) {
    if owed
        .as_ref()
        .is_some_and(|owed| std::ptr::eq(owed.as_ptr(), Arc::as_ptr(intent)))
    {
        *owed = None;
    }
}

fn selection(
    reads: Option<&DrawReads>,
    recording: &Recording,
    binding: BindingRead,
    upload_uses: usize,
) -> Result<Option<Selection>, SessionError> {
    match reads {
        Some(reads) => reads.candidate_with_uses(recording, binding, upload_uses),
        None => Ok(Some(Selection::Draw)),
    }
}

impl Recording {
    fn restore_carried(&mut self) -> Result<(), SessionError> {
        for upload in &self.uploads {
            if !upload.draw {
                continue;
            }
            match &upload.binding {
                UploadBinding::Buffer(binding) => {
                    let candidate = self
                        .frame
                        .buffer_candidate(binding.target)
                        .ok_or(SessionError::StaleTarget)?;
                    self.selected.insert(
                        binding.handle(),
                        Reselection::new(*binding, candidate.lease().clone()),
                    );
                }
                UploadBinding::BakeUniform(_)
                | UploadBinding::ClusterInput(_)
                | UploadBinding::Geometry { .. } => {
                    return Err(SessionError::FrameState);
                }
                UploadBinding::Texture(texture) => {
                    let intent = &texture.intent;
                    let candidate = self
                        .frame
                        .texture_candidate(intent)
                        .ok_or(SessionError::StaleTarget)?;
                    self.textures.insert(
                        texture_handle(intent),
                        TextureSelection::new(
                            intent.clone(),
                            candidate.lease().clone(),
                            texture.epoch,
                            None,
                        ),
                    );
                }
            }
        }
        Ok(())
    }

    fn ensure_upload_pass(&mut self) -> Result<PassId, SessionError> {
        if let Some(pass) = self.upload_pass {
            return Ok(pass);
        }
        let pass = self
            .frame
            .add_pass(Phase::Upload, ExecutionLane::WGPU, &[])?;
        self.upload_pass = Some(pass);
        Ok(pass)
    }

    fn stage_buffer(
        &mut self,
        staging: &mut Staging<'_>,
        binding: Binding,
        draw: bool,
    ) -> Result<bool, SessionError> {
        let target = binding.target;
        if target.size > staging.remaining || self.frame.buffer_candidate(target).is_some() {
            return Ok(false);
        }
        let ready = match staging.session.prepare_buffer(target) {
            Ok(Some(ready)) => ready,
            Ok(None) | Err(SessionError::Budget(_) | SessionError::Capacity) => return Ok(false),
            Err(error) => return Err(error),
        };
        let pass = self.ensure_upload_pass()?;
        let buffer = create_buffer(
            staging.device,
            "streamed storage buffer",
            target.size,
            wgpu::BufferUsages::STORAGE,
        );
        let hold = ready.staging_hold();
        let bytes = ready.bytes().to_vec();
        let candidate = self.frame.stage_buffer(pass, ready, buffer)?;
        let lease = candidate.lease();
        let buffer = lease
            .downcast_resource::<wgpu::Buffer>()
            .ok_or(SessionError::InvalidResource)?;
        self.uploads.push(StagedUpload {
            binding: UploadBinding::Buffer(binding),
            draw,
            guard: Some(
                staging
                    .uploads
                    .stage_stream_buffer(buffer, bytes, lease.clone(), hold),
            ),
            batch: staging.batch.clone(),
        });
        if draw {
            self.selected
                .insert(binding.handle(), Reselection::new(binding, lease.clone()));
        }
        staging.remaining -= target.size;
        Ok(true)
    }

    // The caller owns the ready payload until admission succeeds. A carried write
    // uses the same lease and guard and never calls this method to obtain its bytes.
    fn stage_geometry(
        &mut self,
        staging: &mut Staging<'_>,
        intent: &Arc<GeometryIntent>,
        proof: bool,
        slab: Option<Arc<GeometrySlab>>,
        take_upload: impl FnOnce(GeometryProposalWitness) -> Result<GeometryPayload, SessionError>,
    ) -> Result<Option<GeometryProposalWitness>, SessionError> {
        let bytes = intent.bytes();
        let usage = geometry_usage(intent, &staging.device.limits())?;
        if bytes > staging.remaining || self.frame.geometry_candidate(intent).is_some() {
            return Ok(None);
        }
        match self
            .frame
            .check_capacity(usize::from(self.upload_pass.is_none()), 1)
        {
            Ok(()) => {}
            Err(SessionError::Capacity) => return Ok(None),
            Err(error) => return Err(error),
        }
        let mut pending = None;
        if let Some(slab) = slab {
            match staging
                .session
                .prepare_geometry_in_slab(intent.clone(), &slab)
            {
                Ok(prepared) => pending = prepared,
                Err(SessionError::Budget(_) | SessionError::Capacity) => {}
                Err(error) => return Err(error),
            }
        }
        let pending = match pending {
            Some(pending) => pending,
            None => match staging.session.prepare_geometry(intent.clone()) {
                Ok(Some(pending)) => pending,
                Ok(None) | Err(SessionError::Budget(_) | SessionError::Capacity) => {
                    return Ok(None);
                }
                Err(error) => return Err(error),
            },
        };
        let witness = pending.proposal_witness();
        let mut payload = take_upload(witness.clone())?;
        if payload.bytes.len() as u64 != bytes
            || payload.bytes.capacity() as u64 > payload.reservation.cost().cpu
        {
            return Err(SessionError::InvalidResource);
        }
        let pass = self.ensure_upload_pass()?;
        let hold = pending.staging_hold();
        let candidate = if let Some(binding) = pending.slab_binding() {
            rebase_indices(intent, &mut payload.bytes, binding.vertex_prefix as u32)?;
            self.frame.stage_geometry(pass, pending, ())?
        } else {
            let buffer = create_buffer(staging.device, "streamed geometry page", bytes, usage);
            let candidate = self.frame.stage_geometry(pass, pending, buffer)?;
            if proof {
                staging
                    .session
                    .capture_visibility_proof(&candidate, &payload.bytes);
            }
            candidate
        };
        let lease = candidate.lease();
        let binding = candidate
            .gpu_binding()
            .ok_or(SessionError::InvalidResource)?;
        let hold = hold.with_payload_reservation(payload.reservation);
        let guard = if binding.slab.is_some() {
            staging.uploads.stage_slab_geometry(
                binding.buffer,
                payload.bytes,
                binding.vertices,
                binding.page_indices,
                lease.clone(),
                hold,
            )
        } else {
            staging
                .uploads
                .stage_stream_buffer(binding.buffer, payload.bytes, lease.clone(), hold)
        };
        self.uploads.push(StagedUpload {
            binding: UploadBinding::Geometry {
                intent: intent.clone(),
                allocation: lease.id(),
            },
            draw: false,
            guard: Some(guard),
            batch: staging.batch.clone(),
        });
        staging.remaining -= bytes;
        Ok(Some(witness))
    }

    fn stage_texture(
        &mut self,
        staging: &mut Staging<'_>,
        runtime: &mut TextureRuntime,
        intent: &Arc<TextureIntent>,
        draw: bool,
    ) -> Result<bool, SessionError> {
        let bytes = intent.frame_upload_bytes();
        if bytes > staging.remaining || self.frame.texture_candidate(intent).is_some() {
            return Ok(false);
        }
        let Some(ReadyChain {
            levels,
            copy_source,
            ..
        }) = runtime
            .ready()
            .find(|chain| Arc::ptr_eq(&chain.intent, intent))
        else {
            return Err(SessionError::StaleTarget);
        };
        match self.frame.check_capacity(
            usize::from(self.upload_pass.is_none()),
            1 + usize::from(copy_source.is_some()),
        ) {
            Ok(()) => {}
            Err(SessionError::Capacity) => return Ok(false),
            Err(error) => return Err(error),
        }
        let ready = match staging.session.prepare_texture(intent.clone()) {
            Ok(Some(ready)) => ready,
            Ok(None) | Err(SessionError::Budget(_) | SessionError::Capacity) => return Ok(false),
            Err(SessionError::TooLarge) => {
                runtime.reject(intent, Rejection::TooLarge("texture admission"));
                staging.session.notify_service();
                return Ok(false);
            }
            Err(error) => return Err(error),
        };
        let Some(resource) = PhysicalTexture::create(staging.device, intent) else {
            if intent.copy_src() {
                runtime.disable_mip_reuse(intent);
            } else {
                runtime.reject(intent, Rejection::UploadRejected);
            }
            staging.session.notify_service();
            return Ok(false);
        };
        let copy = if let Some(source) = copy_source {
            let physical = source.downcast_resource::<PhysicalTexture>();
            let Some(copy) = physical.and_then(|physical| {
                StreamMipCopy::new(&physical.texture, &resource.texture, intent.upload_mips())
            }) else {
                runtime.disable_mip_reuse(intent);
                staging.session.notify_service();
                return Ok(false);
            };
            let pass = self.ensure_upload_pass()?;
            let mips = intent.mips() - intent.upload_mips();
            self.frame.stage_texture_copy_source(pass, source, mips)?;
            Some(copy)
        } else {
            None
        };
        let levels = levels
            .iter()
            .take(intent.upload_mips() as usize)
            .cloned()
            .collect();
        let epoch = runtime
            .allocate_view_epoch()
            .map_err(|_| SessionError::IdentityExhausted)?;
        let pass = self.ensure_upload_pass()?;
        let hold = ready.staging_hold();
        let candidate = self.frame.stage_texture(pass, ready, resource)?;
        let lease = candidate.lease();
        let texture = lease
            .downcast_resource::<PhysicalTexture>()
            .ok_or(SessionError::InvalidResource)?;
        let guard = staging.uploads.stage_stream_texture(
            &texture.texture,
            levels,
            copy,
            lease.clone(),
            hold,
        )?;
        let selection = TextureSelection::new(intent.clone(), lease.clone(), epoch, None);
        self.uploads.push(StagedUpload {
            binding: UploadBinding::Texture(selection.identity.clone()),
            draw,
            guard: Some(guard),
            batch: staging.batch.clone(),
        });
        if draw {
            self.textures.insert(texture_handle(intent), selection);
        }
        staging.remaining -= bytes;
        runtime.note_staged(intent.upload_bytes());
        Ok(true)
    }
}

// The verification witness uses the original indices. Rebasing applies only
// to the owned upload bytes after the checked logical page was captured.
fn rebase_indices(
    intent: &GeometryIntent,
    bytes: &mut [u8],
    vertex_prefix: u32,
) -> Result<(), SessionError> {
    let (stride, vertex_bytes, index_count) = intent.layout();
    let vertex_count = (vertex_bytes / u64::from(stride)) as u32;
    let indices = bytes
        .get_mut(vertex_bytes as usize..)
        .ok_or(SessionError::InvalidResource)?;
    let (words, tail) = indices.as_chunks_mut::<4>();
    if !tail.is_empty() || words.len() != index_count as usize {
        return Err(SessionError::InvalidResource);
    }
    for word in words {
        let index = u32::from_le_bytes(*word);
        if index >= vertex_count {
            return Err(SessionError::InvalidResource);
        }
        *word = index
            .checked_add(vertex_prefix)
            .ok_or(SessionError::TooLarge)?
            .to_le_bytes();
    }
    Ok(())
}

fn geometry_usage(
    intent: &GeometryIntent,
    limits: &wgpu::Limits,
) -> Result<wgpu::BufferUsages, SessionError> {
    let mut usage = wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::INDEX;
    let storage = intent.descriptor().usages
        == (Usage::COPY_DST | Usage::VERTEX | Usage::INDEX | Usage::STORAGE);
    if intent.bytes() > limits.max_buffer_size
        || (storage && intent.bytes() > limits.max_storage_buffer_binding_size)
    {
        return Err(SessionError::TooLarge);
    }
    if storage {
        usage |= wgpu::BufferUsages::STORAGE;
    }
    Ok(usage)
}

#[cfg(test)]
mod tests;
