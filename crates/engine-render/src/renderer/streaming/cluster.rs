//! Borrow the actual streaming runtimes when consuming qualified feedback.

use crate::renderer::cluster::FeedbackOutcome;
use crate::scene::Scene;
use crate::streaming::cluster::feedback::{FeedbackTicket, HintResult};
use crate::streaming::cluster::{
    ClusterFeedbackStats, ClusterObservation, QualifiedHint, TargetHint,
};
use crate::upload::BatchState;

use super::Renderer;

impl Renderer {
    pub(in crate::renderer) fn cluster_cache_pressure(&self) -> bool {
        self.streaming
            .as_deref()
            .is_some_and(Streaming::has_ready_uploads)
    }

    pub(in crate::renderer) fn cluster_has_unresolved_recording(&self) -> bool {
        self.streaming.as_ref().is_some_and(|streaming| {
            streaming.recording.is_some()
                || streaming.pending.as_ref().is_some_and(|pending| {
                    matches!(
                        pending.batch_state(),
                        BatchState::Pending | BatchState::Deferred
                    )
                })
        })
    }

    pub(in crate::renderer) fn clear_cluster_hints(&mut self) {
        if let Some(cooked) = self
            .streaming
            .as_deref_mut()
            .and_then(|streaming| streaming.cooked.as_deref_mut())
        {
            if let Some(geometry) = &mut cooked.geometry {
                geometry.clear_cluster_hints();
            }
            if let Some(textures) = &mut cooked.runtime {
                textures.clear_cluster_hints();
            }
        }
    }

    pub(in crate::renderer) fn forget_cluster_view(&mut self) {
        self.invalidate_visibility_view(crate::visibility::HistoryReset::View);
        if let Some(streaming) = &mut self.streaming {
            streaming.prune_visibility_proof();
        }
        if let Some(state) = &mut self.cluster {
            state.invalidate_view();
            self.clear_cluster_hints();
        }
    }

    pub(crate) fn accept_cluster_feedback(
        &mut self,
        scene: &Scene,
        ticket: &FeedbackTicket,
        words: &[u32],
    ) -> FeedbackOutcome {
        let (Some(state), Some(cooked)) = (
            self.cluster.as_deref_mut(),
            self.streaming
                .as_deref_mut()
                .and_then(|streaming| streaming.cooked.as_deref_mut()),
        ) else {
            return FeedbackOutcome::default();
        };
        let (Some(live), Some(geometry), Some(textures)) =
            (state.last_stamp, &mut cooked.geometry, &mut cooked.runtime)
        else {
            return FeedbackOutcome::default();
        };
        let [0, tested, retained, 0, bits @ ..] = words else {
            return FeedbackOutcome::default();
        };
        let id = ticket.id;
        if !state.desktop_feedback
            || ticket.stamp.frame != id.frame
            || ticket.stamp.attempt != id.attempt
            || ticket.dictionary.stamp() != ticket.stamp
            || !ticket.dictionary.matches_stamp(live)
            || cooked.views.selected != live.view
            || state.view_generation != Some(live.view_generation)
            || words.len() != ticket.words as usize
            || bits.len() != ticket.dictionary.len().div_ceil(32)
            || retained > tested
            || scene.id() != live.scene
            || scene.revision() != live.revision
            || self.settings != live.settings
            || textures.selection_revision() != live.texture_revision
            || geometry.cut().epoch() != live.cut
            || state.last_feedback.is_some_and(|prior| prior > id)
        {
            return FeedbackOutcome::default();
        }

        let mut outcome = FeedbackOutcome {
            valid: true,
            ..FeedbackOutcome::default()
        };
        for (word_index, &word) in bits.iter().enumerate() {
            let mut remaining = word;
            while remaining != 0 {
                let offset = remaining.trailing_zeros();
                remaining &= remaining - 1;
                let bit = word_index as u32 * 32 + offset;
                let target = ticket
                    .dictionary
                    .live_target(bit, scene, geometry, textures);
                let result = match target {
                    Some(TargetHint::Geometry(target)) => {
                        geometry.offer_cluster(QualifiedHint { target, bit }, id)
                    }
                    Some(TargetHint::Mip(target)) => {
                        textures.offer_cluster(QualifiedHint { target, bit }, id)
                    }
                    None => HintResult::Stale,
                };
                match result {
                    HintResult::Accepted => outcome.accepted += 1,
                    HintResult::Stale => outcome.stale += 1,
                    HintResult::Capacity => outcome.capacity += 1,
                }
            }
        }
        if let Some(stats) = &mut state.stats {
            let request_bits = bits.iter().map(|word| word.count_ones()).sum();
            if state.last_feedback == Some(id) {
                if let Some(observation) = &mut stats.observation {
                    observation.request_bits += request_bits;
                }
            } else {
                stats.observation = Some(ClusterObservation {
                    frame: id.frame,
                    tested: Some(*tested),
                    retained: Some(*retained),
                    request_bits,
                    map_latency_frames: None,
                    map_latency: None,
                    gpu_interval: None,
                });
            }
        }
        state.last_feedback = Some(id);
        outcome
    }

    pub(in crate::renderer) fn cluster_dispatch_totals(&self, stats: &mut ClusterFeedbackStats) {
        let Some(cooked) = self
            .streaming
            .as_deref()
            .and_then(|streaming| streaming.cooked.as_deref())
        else {
            return;
        };
        let geometry = cooked
            .geometry
            .as_deref()
            .map_or_else(ClusterFeedbackStats::default, |runtime| {
                runtime.cluster_dispatch_stats()
            });
        let textures = cooked
            .runtime
            .as_ref()
            .map_or_else(ClusterFeedbackStats::default, |runtime| {
                runtime.cluster_dispatch_stats()
            });
        stats.hints_accepted = geometry
            .hints_accepted
            .saturating_add(textures.hints_accepted);
        stats.matching_reads = geometry
            .matching_reads
            .saturating_add(textures.matching_reads);
        stats.matching_read_bytes = geometry
            .matching_read_bytes
            .saturating_add(textures.matching_read_bytes);
        stats.delivered = geometry.delivered.saturating_add(textures.delivered);
        stats.delivered_bytes = geometry
            .delivered_bytes
            .saturating_add(textures.delivered_bytes);
        stats.published = geometry.published.saturating_add(textures.published);
        stats.published_bytes = geometry
            .published_bytes
            .saturating_add(textures.published_bytes);
    }

    #[cfg(test)]
    pub(crate) fn cluster_geometry_cpu_locked(&self, key: crate::streaming::ResourceKey) -> bool {
        self.streaming
            .as_deref()
            .and_then(|streaming| streaming.geometry_runtime())
            .is_some_and(|runtime| runtime.cluster_cpu_locked(key))
    }

    #[cfg(test)]
    pub(crate) fn cluster_texture_cpu_locked(&self, key: crate::streaming::ResourceKey) -> bool {
        self.streaming
            .as_deref()
            .and_then(|streaming| streaming.texture_runtime())
            .is_some_and(|runtime| runtime.cluster_cpu_locked(key))
    }

    #[cfg(test)]
    pub(crate) fn lock_cluster_geometry_cpu(&mut self, key: crate::streaming::ResourceKey) -> bool {
        self.streaming
            .as_deref_mut()
            .and_then(|streaming| streaming.cooked.as_deref_mut())
            .and_then(|cooked| cooked.geometry.as_deref_mut())
            .is_some_and(|runtime| runtime.lock_cluster_cpu(key))
    }

    #[cfg(test)]
    pub(crate) fn lock_cluster_texture_cpu(&mut self, key: crate::streaming::ResourceKey) -> bool {
        self.streaming
            .as_deref_mut()
            .and_then(|streaming| streaming.cooked.as_deref_mut())
            .and_then(|cooked| cooked.runtime.as_mut())
            .is_some_and(|runtime| runtime.lock_cluster_cpu(key))
    }
}

use std::sync::Arc;

use crate::error::RenderError;
use crate::renderer::cluster::compact;
use crate::renderer::cluster::gpu::{self, GpuView};
use crate::renderer::cluster::resources::{Resources, Staged, TableBuffer, Write};
use crate::streaming::cluster::FrameStamp;
use crate::streaming::geometry::GeometryRuntime;
use crate::streaming::session::{
    Access, ExecutionLane, PassId, Phase, ResidentLease, ResourceRange, ResourceUse, SessionError,
    StreamSession, Usage,
};
use crate::streaming::texture::TextureRuntime;
use crate::upload::{Batch, UploadQueue};

use super::cooked::SampledView;
use super::frames::{Recording, StagedUpload, UploadBinding};
use super::{ReceiptView, Streaming, stream_error};

pub(in crate::renderer) struct ArgumentRead {
    pub(in crate::renderer) compute: PassId,
    pub(in crate::renderer) lease: ResidentLease,
    pub(super) compact: Option<CompactRead>,
}

pub(super) struct CompactRead {
    pub(super) compute: PassId,
    pub(super) scratch: ResidentLease,
    pub(super) argument_bytes: u64,
    pub(super) legacy: bool,
}

impl Streaming {
    pub(in crate::renderer) fn cluster_inputs(
        &self,
    ) -> Option<(&StreamSession, &GeometryRuntime, &TextureRuntime)> {
        Some((
            &self.session,
            self.geometry_runtime()?,
            self.texture_runtime()?,
        ))
    }

    pub(in crate::renderer) fn cluster_selection(
        &self,
        scene: &Scene,
        output: ReceiptView,
        view: GpuView,
        view_generation: u64,
        samples: u32,
        cut: u64,
    ) -> Result<FrameStamp, SessionError> {
        self.visibility_stamp(scene, output, view.vp, view_generation, samples, cut)
    }

    pub(in crate::renderer) fn visibility_stamp(
        &self,
        scene: &Scene,
        output: ReceiptView,
        vp: engine_core::glam::Mat4,
        view_generation: u64,
        samples: u32,
        cut: u64,
    ) -> Result<FrameStamp, SessionError> {
        let cooked = self.cooked.as_ref().ok_or(SessionError::HostNotAttached)?;
        let recording = self.recording.as_ref().ok_or(SessionError::FrameState)?;
        Ok(FrameStamp {
            frame: recording.frame.id(),
            attempt: recording.frame.attempt()?,
            scene: output.scene,
            revision: output.revision,
            view: cooked.views.selected,
            view_generation,
            cut,
            binding_revision: self.geometry_binding_revision,
            texture_revision: self
                .texture_runtime()
                .map_or(0, TextureRuntime::selection_revision),
            extent: output.size,
            format: output.format,
            intermediate: output.intermediate,
            settings: output.settings,
            sample_count: samples,
            view_projection_bits: vp.to_cols_array().map(f32::to_bits),
            population_revision: scene
                .population_revision()
                .ok_or(SessionError::IdentityExhausted)?,
        })
    }

    pub(in crate::renderer) fn cluster_frame(
        &self,
    ) -> Option<(crate::streaming::session::FrameId, u64)> {
        let frame = &self.recording.as_ref()?.frame;
        Some((frame.id(), frame.attempt().ok()?))
    }

    pub(in crate::renderer) fn cluster_sampled(
        &self,
        texture: crate::TextureHandle,
    ) -> Option<SampledView<'_>> {
        self.recording.as_ref()?.sampled_view(texture)
    }

    pub(in crate::renderer) fn cluster_session(&mut self) -> &mut StreamSession {
        &mut self.session
    }

    pub(in crate::renderer) fn cluster_slabs_enabled(&self) -> bool {
        self.session.geometry_slab_batching()
    }

    pub(in crate::renderer) fn cluster_fits(
        &self,
        layout: gpu::Layout,
        environment_reads: usize,
        cached: bool,
        diagnostic: bool,
        compact: Option<&compact::Plan>,
    ) -> bool {
        let Some(recording) = &self.recording else {
            return false;
        };
        let Some(reads) = recording.draw_footprint else {
            return false;
        };
        let feedback = usize::from(layout.keys != 0);
        let passes = usize::from(recording.upload_pass.is_none())
            + 1
            + feedback * 2
            + usize::from(diagnostic)
            + usize::from(compact.is_some());
        let uses = 1
            + usize::from(!cached)
            + 4
            + 1
            + feedback * 3
            + 2 * usize::from(diagnostic)
            + compact.map_or(0, compact::Plan::additional_uses);
        let input_bytes = if cached { 0 } else { layout.table_bytes() };
        recording.upload_remaining
            >= input_bytes + gpu::PARAM_BYTES + compact.map_or(0, |plan| plan.config_bytes)
            && reads
                .with_environment(environment_reads)
                .check(&recording.frame, passes, uses)
                .is_ok()
    }

    pub(in crate::renderer) fn stage_cluster(
        &mut self,
        uploads: &mut UploadQueue,
        batch: &Arc<Batch>,
        resources: Resources,
        diagnostic: bool,
    ) -> Result<Staged, RenderError> {
        let recording = self
            .recording
            .as_mut()
            .ok_or_else(|| stream_error(SessionError::FrameState))?;
        let Resources {
            uniform,
            input,
            arguments,
            feedback,
            readback,
            mut execution,
            compact,
        } = resources;
        let upload = match recording.upload_pass {
            Some(pass) => pass,
            None => {
                let pass = recording
                    .frame
                    .add_pass(Phase::Upload, ExecutionLane::WGPU, &[])
                    .map_err(stream_error)?;
                recording.upload_pass = Some(pass);
                pass
            }
        };
        let uniform = recording
            .stage_cluster_write(uploads, batch, upload, uniform)
            .map_err(stream_error)?;
        let input = match input {
            TableBuffer::Staged(write) => recording
                .stage_cluster_write(uploads, batch, upload, *write)
                .map_err(stream_error)?,
            TableBuffer::Resident(lease) => lease,
        };
        let sampled = readback.is_some() && !diagnostic;
        let after = if sampled {
            let clear = recording
                .frame
                .add_pass(Phase::Copy, ExecutionLane::WGPU, &[upload])
                .map_err(stream_error)?;
            recording
                .frame
                .record_use(
                    clear,
                    &feedback,
                    ResourceUse::buffer(0, feedback.bytes(), Usage::COPY_DST, Access::Write),
                )
                .map_err(stream_error)?;
            clear
        } else {
            upload
        };
        let compute = recording
            .frame
            .add_pass(Phase::Compute, ExecutionLane::WGPU, &[after])
            .map_err(stream_error)?;
        let feedback_access = if sampled {
            Access::ReadWrite
        } else {
            Access::Write
        };
        for (lease, usage, access) in [
            (&uniform, Usage::UNIFORM, Access::Read),
            (&input, Usage::STORAGE, Access::Read),
            (&arguments, Usage::STORAGE, Access::Write),
            (&feedback, Usage::STORAGE, feedback_access),
        ] {
            recording
                .frame
                .record_use(
                    compute,
                    lease,
                    ResourceUse::buffer(0, lease.bytes(), usage, access),
                )
                .map_err(stream_error)?;
        }
        let (compact_draw, compact_read) = if let Some(compact) = compact {
            let config = recording
                .stage_cluster_write(uploads, batch, upload, compact.config)
                .map_err(stream_error)?;
            let draw = compact.draw;
            let compact_pass = recording
                .frame
                .add_pass(Phase::Compute, ExecutionLane::WGPU, &[compute])
                .map_err(stream_error)?;
            for (lease, access) in [
                (&arguments, Access::Read),
                (&config, Access::Read),
                (&draw.scratch, Access::Write),
            ] {
                recording
                    .frame
                    .record_use(
                        compact_pass,
                        lease,
                        ResourceUse::buffer(0, lease.bytes(), Usage::STORAGE, access),
                    )
                    .map_err(stream_error)?;
            }
            for source in draw.sources() {
                recording
                    .frame
                    .record_slab_index_storage(compact_pass, source)
                    .map_err(stream_error)?;
            }
            let read = CompactRead {
                compute: compact_pass,
                scratch: draw.scratch.clone(),
                argument_bytes: draw.argument_bytes(),
                legacy: draw.uses_legacy_arguments(),
            };
            execution.compact = Some(compact.command);
            (Some(draw), Some(read))
        } else {
            (None, None)
        };
        recording.cluster_draw = Some(ArgumentRead {
            compute,
            lease: arguments.clone(),
            compact: compact_read,
        });
        if let Some(readback) = &readback {
            let source = if diagnostic { &arguments } else { &feedback };
            let copy = recording
                .frame
                .add_pass(Phase::Copy, ExecutionLane::WGPU, &[compute])
                .map_err(stream_error)?;
            recording
                .frame
                .record_use(
                    copy,
                    source,
                    ResourceUse::buffer(0, source.bytes(), Usage::COPY_SRC, Access::Read),
                )
                .map_err(stream_error)?;
            recording
                .frame
                .record_use(
                    copy,
                    readback,
                    ResourceUse::buffer(0, readback.bytes(), Usage::COPY_DST, Access::Write),
                )
                .map_err(stream_error)?;
        }
        Ok(Staged {
            execution,
            input,
            arguments,
            readback,
            compact: compact_draw,
        })
    }
}

impl Recording {
    fn stage_cluster_write(
        &mut self,
        uploads: &mut UploadQueue,
        batch: &Arc<Batch>,
        upload: PassId,
        write: Write,
    ) -> Result<ResidentLease, SessionError> {
        let Write {
            buffer,
            bytes,
            pending,
        } = write;
        let size = bytes.len() as u64;
        let remaining = self
            .upload_remaining
            .checked_sub(size)
            .ok_or(SessionError::Capacity)?;
        let staging = pending.staging_hold().ok_or(SessionError::FrameState)?;
        let allocation = self.frame.stage_resource(
            upload,
            pending,
            buffer.clone(),
            ResourceRange::Buffer { offset: 0, size },
        )?;
        let guard = uploads.stage_stream_buffer(&buffer, bytes, allocation.clone(), staging);
        self.uploads.push(StagedUpload {
            binding: UploadBinding::ClusterInput(allocation.id()),
            draw: false,
            guard: Some(guard),
            batch: batch.clone(),
        });
        self.upload_remaining = remaining;
        Ok(allocation)
    }
}
