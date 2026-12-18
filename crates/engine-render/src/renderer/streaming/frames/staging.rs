//! Preparation for new and carried buffer and texture uploads.

use std::collections::BTreeMap;
use std::ops::Bound::{Excluded, Unbounded};
use std::sync::Arc;

use super::super::cooked::{texture_handle, PhysicalTexture, TextureSelection};
use super::super::Binding;
use super::admission::{BindingRead, DrawReads, Selection};
use super::{
    Bindings, EncodedStream, Recording, Reselection, StagedUpload, Streaming, UploadBinding,
};
use crate::handle::{BufferHandle, TextureHandle};
use crate::renderer::shared::create_buffer;
use crate::streaming::session::{
    ExecutionLane, FrameUses, PassId, Phase, SessionError, StreamSession, TextureIntent,
    TextureWait,
};
use crate::streaming::texture::{ReadyChain, Rejection, TextureRuntime};
use crate::upload::{Batch, UploadQueue};

#[derive(Default)]
pub(in crate::renderer::streaming) struct AdmissionCursor {
    buffer: Option<BufferHandle>,
    texture: Option<TextureHandle>,
    texture_first: bool,
}

struct Staging<'a> {
    device: &'a wgpu::Device,
    uploads: &'a mut UploadQueue,
    batch: &'a Arc<Batch>,
    session: &'a mut StreamSession,
    remaining: u64,
}

impl Streaming {
    pub(in crate::renderer::streaming) fn begin(
        &mut self,
        device: &wgpu::Device,
        uploads: &mut UploadQueue,
        batch: &Arc<Batch>,
        generation: u64,
        supplied: Option<FrameUses>,
        environment_reads: bool,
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
        if let Some(cooked) = &self.cooked {
            if let Some(runtime) = &cooked.runtime {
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
        }
        let readback = supplied.is_some();
        let (frame, carried) = if let Some(frame) = supplied {
            (frame, Vec::new())
        } else if let Some(deferred) = deferred {
            deferred.reopen()?
        } else if environment_reads
            || !selected.is_empty()
            || !textures.is_empty()
            || self.has_ready_uploads()
        {
            let frame = match self.session.begin_frame(generation) {
                Ok(frame) => frame,
                Err(SessionError::Budget(_) | SessionError::Capacity)
                    if !environment_reads && selected.is_empty() && textures.is_empty() =>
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
        if let Some(cooked) = &self.cooked {
            if let Some(runtime) = &cooked.runtime {
                // Three possible material passes, one upload pass, two baked
                // environment reads in the main pass, plus optional readback.
                let buffers = self.bindings.len();
                let textures = cooked.installs.iter().fold(0usize, |n, install| {
                    n.saturating_add(install.textures().len())
                });
                let writes = buffers.saturating_add(runtime.max_candidates_per_frame() as usize);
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
        if let Some(runtime) = self
            .cooked
            .as_mut()
            .and_then(|cooked| cooked.runtime.as_mut())
        {
            changed = stage_mixed(
                recording,
                &mut staging,
                runtime,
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
    bindings: &Bindings,
    cursor: &mut AdmissionCursor,
    mut reads: Option<&mut DrawReads>,
) -> Result<bool, SessionError> {
    staging.session.texture_wait(TextureWait::Upload, None)?;
    let previous = cursor.buffer;
    let mut buffer_work = bindings
        .range((previous.map_or(Unbounded, Excluded), Unbounded))
        .chain(
            bindings
                .range(..)
                .take_while(|(&handle, _)| previous.is_some_and(|last| handle <= last)),
        );
    let start_texture = cursor.texture;
    let mut previous_texture = None;
    let mut texture_count = recording
        .uploads
        .iter()
        .filter(|upload| matches!(upload.binding, UploadBinding::Texture(_)))
        .count() as u32;
    let limit = runtime.max_candidates_per_frame();
    let use_limit = staging.session.stream_use_limit();
    let mut changed = false;
    cursor.texture_first = !cursor.texture_first;
    while staging.remaining != 0 && recording.uploads.len() < use_limit {
        if let Some(plan) = reads.as_deref() {
            match plan.check_write(recording) {
                Ok(()) => {}
                Err(SessionError::Capacity) => break,
                Err(error) => return Err(error),
            }
        }
        let mut advanced = false;
        for textures in [cursor.texture_first, !cursor.texture_first] {
            if recording.uploads.len() >= use_limit {
                break;
            }
            if textures {
                if texture_count >= limit {
                    continue;
                }
                let Some(intent) = runtime
                    .next_ready_after(previous_texture, start_texture)
                    .map(|chain| chain.intent.clone())
                else {
                    continue;
                };
                advanced = true;
                let handle = texture_handle(&intent);
                previous_texture = Some((runtime.resident(handle).is_some(), handle));
                let binding = BindingRead::Texture(handle);
                let Some(selection) = selection(reads.as_deref(), recording, binding)? else {
                    continue;
                };
                let draw = selection.draws();
                if recording.stage_texture(staging, runtime, &intent, draw)? {
                    texture_count += 1;
                    cursor.texture = Some(handle);
                    changed |= draw;
                    if let Some(plan) = reads.as_deref_mut() {
                        plan.accept(binding, selection);
                    }
                }
            } else if let Some((&handle, &binding)) = buffer_work.next() {
                advanced = true;
                let read = BindingRead::Buffer(handle);
                let Some(selection) = selection(reads.as_deref(), recording, read)? else {
                    continue;
                };
                let draw = selection.draws();
                if recording.stage_buffer(staging, binding, draw)? {
                    cursor.buffer = Some(handle);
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

fn selection(
    reads: Option<&DrawReads>,
    recording: &Recording,
    binding: BindingRead,
) -> Result<Option<Selection>, SessionError> {
    match reads {
        Some(reads) => reads.candidate(recording, binding),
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
                UploadBinding::BakeUniform(_) => return Err(SessionError::FrameState),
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

    fn stage_texture(
        &mut self,
        staging: &mut Staging<'_>,
        runtime: &mut TextureRuntime,
        intent: &Arc<TextureIntent>,
        draw: bool,
    ) -> Result<bool, SessionError> {
        let bytes = intent.bytes();
        if bytes > staging.remaining || self.frame.texture_candidate(intent).is_some() {
            return Ok(false);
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
            runtime.reject(intent, Rejection::UploadRejected);
            staging.session.notify_service();
            return Ok(false);
        };
        let epoch = runtime
            .allocate_view_epoch()
            .map_err(|_| SessionError::IdentityExhausted)?;
        let Some(ReadyChain { levels, .. }) = runtime
            .ready()
            .find(|chain| Arc::ptr_eq(&chain.intent, intent))
        else {
            return Err(SessionError::StaleTarget);
        };
        let pass = self.ensure_upload_pass()?;
        let hold = ready.staging_hold();
        let candidate = self.frame.stage_texture(pass, ready, resource)?;
        let lease = candidate.lease();
        let texture = lease
            .downcast_resource::<PhysicalTexture>()
            .ok_or(SessionError::InvalidResource)?;
        let guard = staging.uploads.stage_stream_texture(
            &texture.texture,
            levels.clone(),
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
        runtime.note_staged(bytes);
        Ok(true)
    }
}
