//! Exact fixed-slot cluster drawing.

pub(super) mod compact;
mod draw;
pub(super) mod gpu;
mod oracle;
pub(super) mod resources;
mod table;

pub(super) use draw::ClusterPlan;
pub(super) mod visibility;

pub(crate) use table::RequestDictionary;

#[derive(Default)]
pub(crate) struct FeedbackOutcome {
    pub(crate) valid: bool,
    pub(crate) accepted: u32,
    pub(crate) stale: u32,
    pub(crate) capacity: u32,
}

use super::Renderer;
use crate::streaming::cluster::feedback::FeedbackTicket;
use crate::streaming::cluster::{
    ClusterCapabilities, ClusterMode, ClusterOptions, ClusterReason, ClusterStats, FeedbackId,
    FeedbackPermit, FrameStamp,
};
use crate::streaming::session::{FrameId, SessionError, SubmittedFrame};
use crate::upload::BatchState;

pub(super) struct State {
    pub(super) options: ClusterOptions,
    pub(super) capabilities: Option<ClusterCapabilities>,
    pub(super) pipeline: Option<Result<gpu::Pipeline, ClusterReason>>,
    compact_pipeline: Option<Result<compact::Pipeline, ClusterReason>>,
    pub(super) desktop_feedback: bool,
    pub(super) permit: Option<FeedbackPermit>,
    pub(super) view_generation: Option<u64>,
    pub(super) pending: Option<Pending>,
    pub(super) last_stamp: Option<FrameStamp>,
    pub(super) last_sample: Option<FrameStamp>,
    pub(super) last_feedback: Option<FeedbackId>,
    pub(super) stats: Option<ClusterStats>,
    cache: Option<Cache>,
    #[cfg(test)]
    capture_arguments: bool,
}

#[cfg(test)]
pub(crate) struct ClusterArgumentTicket {
    pub(crate) stamp: FrameStamp,
    pub(crate) readback: crate::streaming::session::ResidentLease,
    pub(crate) expected: Vec<[u32; 5]>,
}

pub(super) struct Pending {
    pub(super) frame: FrameId,
    pub(super) attempt: u64,
    pub(super) stamp: Option<FrameStamp>,
    pub(super) sampled: bool,
    pub(super) stats: ClusterStats,
    pub(super) ticket: Option<FeedbackTicket>,
    cache: Option<Cache>,
    #[cfg(test)]
    arguments: Option<ClusterArgumentTicket>,
}

impl State {
    fn new(options: ClusterOptions, capabilities: Option<ClusterCapabilities>) -> Self {
        Self {
            options,
            capabilities,
            pipeline: None,
            compact_pipeline: None,
            desktop_feedback: false,
            permit: None,
            view_generation: Some(1),
            pending: None,
            last_stamp: None,
            last_sample: None,
            last_feedback: None,
            stats: None,
            cache: None,
            #[cfg(test)]
            capture_arguments: false,
        }
    }

    pub(super) fn invalidate_view(&mut self) {
        self.view_generation = self
            .view_generation
            .and_then(|generation| generation.checked_add(1));
        self.permit = None;
        self.pending = None;
        self.last_stamp = None;
        self.last_sample = None;
        self.last_feedback = None;
        self.cache = None;
    }

    pub(super) fn invalidate_device(&mut self) {
        self.invalidate_view();
        self.capabilities = None;
        self.pipeline = None;
        self.compact_pipeline = None;
        self.stats = None;
    }
}

impl Renderer {
    /// Selects an optional cluster strategy for subsequent recordings.
    ///
    /// A matching capability snapshot is required for indirect draws. A
    /// trusted desktop Engine can additionally enable asynchronous feedback.
    pub fn set_cluster_options(
        &mut self,
        options: ClusterOptions,
        caps: Option<ClusterCapabilities>,
    ) -> Result<(), SessionError> {
        self.check_cluster_options_change()?;
        self.clear_cluster_hints();
        self.cluster = match options.mode() {
            ClusterMode::Direct => None,
            ClusterMode::CpuOracle | ClusterMode::Indirect | ClusterMode::Auto => {
                Some(Box::new(State::new(options, caps)))
            }
        };
        Ok(())
    }

    pub(crate) fn check_cluster_options_change(&self) -> Result<(), SessionError> {
        if self
            .pending
            .as_ref()
            .is_some_and(|batch| batch.ticket.state() == BatchState::Pending)
            || self.cluster_has_unresolved_recording()
        {
            return Err(SessionError::FrameState);
        }
        Ok(())
    }

    pub(crate) fn cluster_options(&self) -> ClusterOptions {
        self.cluster
            .as_ref()
            .map_or_else(ClusterOptions::default, |state| state.options)
    }

    /// Returns cluster statistics for the most recent accepted presentation.
    pub fn cluster_stats(&self) -> Option<ClusterStats> {
        let mut stats = self.cluster.as_ref()?.stats?;
        self.cluster_dispatch_totals(&mut stats.feedback);
        Some(stats)
    }

    pub(crate) fn set_desktop_feedback(&mut self, enabled: bool) {
        if let Some(state) = &mut self.cluster
            && state.desktop_feedback != enabled
        {
            state.invalidate_view();
            state.desktop_feedback = enabled;
            self.clear_cluster_hints();
        }
    }

    pub(crate) fn set_feedback_permit(&mut self, permit: Option<FeedbackPermit>) {
        if let Some(state) = &mut self.cluster
            && state.desktop_feedback
        {
            state.permit = permit;
        }
    }

    pub(crate) fn take_cluster_ticket(
        &mut self,
        submitted: &SubmittedFrame,
    ) -> Option<FeedbackTicket> {
        let pending = self.cluster.as_mut()?.pending.as_mut()?;
        if submitted.id() != pending.frame || submitted.attempt() != pending.attempt {
            return None;
        }
        pending.ticket.take()
    }

    #[cfg(test)]
    pub(crate) fn request_cluster_arguments(&mut self) {
        if let Some(state) = &mut self.cluster {
            state.capture_arguments = true;
        }
    }

    #[cfg(test)]
    pub(crate) fn take_cluster_arguments(
        &mut self,
        submitted: &SubmittedFrame,
    ) -> Option<ClusterArgumentTicket> {
        let pending = self.cluster.as_mut()?.pending.as_mut()?;
        if submitted.id() != pending.frame || submitted.attempt() != pending.attempt {
            return None;
        }
        pending.arguments.take()
    }

    pub(crate) fn discard_cluster_feedback(&mut self, frame: FrameId) {
        if let Some(state) = &mut self.cluster
            && state
                .pending
                .as_ref()
                .is_some_and(|pending| pending.frame == frame)
        {
            state.pending = None;
        }
    }

    pub(super) fn abandon_cluster_plan(&mut self) {
        if let Some(state) = &mut self.cluster {
            state.pending = None;
            state.permit = None;
        }
    }

    pub(super) fn publish_cluster_frame(&mut self, submitted: &SubmittedFrame) {
        let Some(state) = &mut self.cluster else {
            return;
        };
        let Some(pending) = state.pending.take() else {
            return;
        };
        if pending.frame != submitted.id() || pending.attempt != submitted.attempt() {
            state.pending = Some(pending);
            return;
        }
        state.last_stamp = pending.stamp;
        if pending.sampled {
            state.last_sample = pending.stamp;
        }
        let mut stats = pending.stats;
        stats.frame = Some(pending.frame);
        stats.observation = state.stats.and_then(|previous| previous.observation);
        state.stats = Some(stats);
        state.cache = pending.cache;
    }
}

use std::sync::{Arc, Weak};

use crate::draw_list::Batch;
use crate::error::RenderError;
use crate::scene::Scene;
use crate::streaming::cluster::ClusterFeedback;
use crate::streaming::geometry::{GeometryRuntime, ResidentCut};
use crate::upload::UploadQueue;

use super::streaming::ReceiptView;

#[derive(Clone, Copy)]
pub(super) struct Input<'a> {
    pub(super) scene: &'a Scene,
    pub(super) cut: Option<&'a ResidentCut>,
    pub(super) output: ReceiptView,
    pub(super) view: gpu::GpuView,
    pub(super) samples: u32,
    pub(super) compatible: bool,
    pub(super) environment_reads: usize,
}

impl Renderer {
    pub(super) fn release_cluster_cache_for_pressure(&mut self) {
        if self
            .cluster
            .as_ref()
            .is_some_and(|state| state.cache.is_some())
            && self.cluster_cache_pressure()
            && let Some(state) = &mut self.cluster
        {
            state.cache = None;
        }
    }

    pub(super) fn prepare_clusters(
        &mut self,
        device: &wgpu::Device,
        uploads: &mut UploadQueue,
        input: Input<'_>,
        batch_kind: impl Fn(&Renderer, &Batch) -> Option<bool>,
    ) -> Result<Option<ClusterPlan>, RenderError> {
        let (Some(state), Some(streaming)) = (&self.cluster, &self.streaming) else {
            return Ok(None);
        };
        let Some((frame, attempt)) = streaming.cluster_frame() else {
            return Ok(None);
        };
        let feedback_reason = match (state.options.feedback(), state.desktop_feedback) {
            (ClusterFeedback::Cpu, _) => ClusterReason::Disabled,
            (ClusterFeedback::Desktop, false) => ClusterReason::RestrictedHost,
            (ClusterFeedback::Desktop, true) => ClusterReason::NoFeedbackWork,
        };
        let mut pending = Pending {
            frame,
            attempt,
            stamp: None,
            sampled: false,
            stats: ClusterStats {
                requested: state.options.mode(),
                feedback_requested: state.options.feedback(),
                feedback_reason,
                compact_reason: if !state.options.slab_compaction() {
                    ClusterReason::Disabled
                } else if streaming.cluster_slabs_enabled() {
                    ClusterReason::IncompatibleFrame
                } else {
                    ClusterReason::NoEligibleBatches
                },
                ..ClusterStats::default()
            },
            ticket: None,
            cache: None,
            #[cfg(test)]
            arguments: None,
        };
        let result = self.try_prepare_clusters(device, uploads, input, batch_kind, &mut pending)?;
        let Some(state) = &mut self.cluster else {
            return Ok(None);
        };
        if result.is_none() {
            pending.stats.direct_batches += pending.stats.cluster_batches;
            pending.stats.cluster_batches = 0;
        }
        state.pending = Some(pending);
        Ok(result)
    }

    fn try_prepare_clusters(
        &mut self,
        device: &wgpu::Device,
        uploads: &mut UploadQueue,
        input: Input<'_>,
        batch_kind: impl Fn(&Renderer, &Batch) -> Option<bool>,
        pending: &mut Pending,
    ) -> Result<Option<ClusterPlan>, RenderError> {
        let Some(state) = &mut self.cluster else {
            return Ok(None);
        };
        let permit = state.permit.take();
        #[cfg(not(test))]
        let diagnostic = false;
        #[cfg(test)]
        let diagnostic = state.capture_arguments;
        let options = state.options;
        if !input.compatible {
            pending.stats.reason = ClusterReason::IncompatibleFrame;
            return Ok(None);
        }
        let Some(cut) = input.cut.filter(|cut| !cut.is_empty()) else {
            pending.stats.reason = ClusterReason::NoEligibleBatches;
            return Ok(None);
        };
        let Some(streaming) = &self.streaming else {
            return Ok(None);
        };
        let Some(view_generation) = state.view_generation else {
            pending.stats.reason = ClusterReason::StaleInput;
            return Ok(None);
        };
        let Ok(stamp) = streaming.cluster_selection(
            input.scene,
            input.output,
            input.view,
            view_generation,
            input.samples,
            cut.epoch(),
        ) else {
            pending.stats.reason = ClusterReason::StaleInput;
            return Ok(None);
        };
        pending.stats.cut_epoch = cut.epoch();
        let oracle = options.mode() == ClusterMode::CpuOracle;
        let sample = !diagnostic
            && !oracle
            && state.desktop_feedback
            && permit.is_some()
            && needs_report(state.last_sample, stamp);
        if state.desktop_feedback && permit.is_none() {
            pending.stats.feedback_reason = ClusterReason::FeedbackBusy;
        }
        let limits = if oracle {
            None
        } else {
            let Some(caps) = state
                .capabilities
                .as_ref()
                .filter(|caps| caps.matches_device(device))
            else {
                pending.stats.reason = ClusterReason::WrongDevice;
                return Ok(None);
            };
            if !caps.downlevel_flags().contains(
                wgpu::DownlevelFlags::COMPUTE_SHADERS | wgpu::DownlevelFlags::INDIRECT_EXECUTION,
            ) {
                pending.stats.reason = ClusterReason::UnsupportedDevice;
                return Ok(None);
            }
            Some(caps.limits().clone())
        };
        let allow_motion_reuse = options.mode() == ClusterMode::Indirect
            && options.feedback() == ClusterFeedback::Cpu
            && !state.desktop_feedback
            && !diagnostic
            && self.visibility.is_none()
            && !options.slab_compaction();
        let cache = self
            .cluster
            .as_ref()
            .and_then(|state| state.cache.as_ref())
            .filter(|cache| {
                !sample
                    && (cache.matches(stamp, &self.draws, self.draw_batches.len(), input.scene)
                        || (allow_motion_reuse
                            && cache.matches_motion(self, &input, stamp, &batch_kind)))
            })
            .cloned();
        let table = if let Some(cache) = &cache {
            cache.populate(&mut pending.stats);
            cache.table.clone()
        } else {
            match self.cluster_table(
                &input,
                stamp,
                options,
                sample,
                &batch_kind,
                &mut pending.stats,
            ) {
                Ok(table) => table,
                Err(reason) => {
                    pending.stats.reason = reason;
                    return Ok(None);
                }
            }
        };
        let Some(limits) = limits else {
            return Ok(Some(oracle_plan(table, input.view.vp, pending)));
        };

        // Only a fresh freeze can attest to a cut. An exact cache hit keeps
        // its original witness, even if its live frame stamp has advanced.
        let motion = if let Some(cache) = &cache {
            cache.motion.clone()
        } else if allow_motion_reuse {
            streaming.cluster_inputs().and_then(|(_, geometry, _)| {
                MotionIdentity::capture(input.scene, cut, geometry, self.draws.len())
            })
        } else {
            None
        };
        let compact_compatible = self.visibility.is_none();
        let Some(state) = &mut self.cluster else {
            return Ok(None);
        };
        let pipeline = match state
            .pipeline
            .get_or_insert_with(|| gpu::Pipeline::new(device))
        {
            Ok(pipeline) => pipeline,
            Err(reason) => {
                pending.stats.reason = *reason;
                return Ok(None);
            }
        };
        let (Some(streaming), Some(batch)) = (&mut self.streaming, &self.pending) else {
            return Ok(None);
        };
        let mut failure = ClusterReason::Limit;
        for feedback in [true, false] {
            if feedback && !sample {
                continue;
            }
            let layout = match gpu::Layout::new(&table, feedback) {
                Ok(layout) => layout,
                Err(reason) => {
                    failure = reason;
                    continue;
                }
            };
            if layout.slots > options.max_slots() || layout.check_device(&limits).is_err() {
                failure = ClusterReason::Limit;
                continue;
            }
            let cached = cache.as_ref().map(|cache| &cache.buffer);
            let cpu_bytes = cache
                .as_ref()
                .map_or(pending.stats.table_bytes_built, |cache| cache.cpu_bytes);
            let additional = cpu_bytes
                + gpu::PARAM_BYTES
                + layout.table_bytes() * (1 + u64::from(cached.is_none()))
                + layout.argument_bytes()
                + layout.feedback_bytes() * (1 + 2 * u64::from(layout.keys != 0))
                + if diagnostic {
                    layout.argument_bytes() * 3
                } else {
                    0
                };
            if additional > options.max_bytes() {
                failure = ClusterReason::Limit;
                continue;
            }
            if !streaming.cluster_fits(
                layout,
                input.environment_reads,
                cached.is_some(),
                diagnostic,
                None,
            ) {
                failure = ClusterReason::ReceiptCapacity;
                continue;
            }
            let mut resources = match resources::allocate(
                device,
                streaming.cluster_session(),
                stamp.frame.device_generation,
                resources::AllocationInput {
                    table: &table,
                    view: input.view,
                    layout,
                    pipeline,
                    cached,
                    diagnostic,
                },
            ) {
                Ok(resources) => resources,
                Err(reason) => {
                    failure = reason;
                    continue;
                }
            };
            if options.slab_compaction() && compact_compatible && streaming.cluster_slabs_enabled()
            {
                let generation = stamp.frame.device_generation;
                let ceiling = options.max_bytes() - additional;
                let compact = (|| {
                    if !cut.missing().is_empty() {
                        return Err(ClusterReason::MissingGeometry);
                    }
                    if pending.stats.triangle_upper_bound.saturating_mul(12) > ceiling {
                        return Err(ClusterReason::Limit);
                    }
                    let plan = compact::Plan::new(
                        &table,
                        cut,
                        streaming.cluster_session(),
                        generation,
                        &limits,
                        ceiling,
                    )?;
                    if !streaming.cluster_fits(
                        layout,
                        input.environment_reads,
                        cached.is_some(),
                        diagnostic,
                        Some(&plan),
                    ) {
                        return Err(ClusterReason::ReceiptCapacity);
                    }
                    let compact_pipeline = state
                        .compact_pipeline
                        .get_or_insert_with(|| compact::Pipeline::new(device))
                        .as_ref()
                        .map_err(|reason| *reason)?;
                    let session = streaming.cluster_session();
                    let scratch = session
                        .cluster_scratch(generation, plan.scratch_bytes())
                        .map_err(|error| {
                            if matches!(error, SessionError::Capacity) {
                                ClusterReason::Budget
                            } else {
                                ClusterReason::ReceiptCapacity
                            }
                        })?;
                    compact::allocate(
                        device,
                        session,
                        generation,
                        compact_pipeline,
                        compact::AllocationInput {
                            table: &table,
                            frozen: &resources.arguments,
                            plan,
                            cached_scratch: scratch.as_ref(),
                        },
                    )
                    .inspect(|_| pending.stats.compact_scratch_reused = scratch.is_some())
                })();
                match compact {
                    Ok(compact) => {
                        let plan = &compact.draw.plan;
                        pending.stats.compact_reason = ClusterReason::None;
                        pending.stats.compact_calls =
                            plan.groups.len() as u32 * compact::CALLS_PER_GROUP;
                        pending.stats.compact_dispatches = plan.dispatch_count();
                        pending.stats.compact_config_bytes = plan.config_bytes;
                        pending.stats.compact_index_bytes = plan.index_bytes();
                        pending.stats.compact_argument_bytes = plan.argument_bytes();
                        pending.stats.compact_cpu_bytes = plan.cpu_bytes;
                        resources.compact = Some(compact);
                    }
                    Err(reason) => pending.stats.compact_reason = reason,
                }
            }
            let staged = streaming.stage_cluster(uploads, &batch.ticket, resources, diagnostic)?;
            let resources::Staged {
                execution,
                input: input_lease,
                arguments,
                readback,
                compact,
            } = staged;
            if let Some(draw) = &compact {
                streaming
                    .cluster_session()
                    .cache_cluster_scratch(&draw.scratch);
            }
            pending.stamp = Some(stamp);
            pending.stats.effective = ClusterMode::Indirect;
            pending.stats.reason = ClusterReason::None;
            pending.stats.workgroups =
                layout.groups() + pending.stats.compact_calls / compact::CALLS_PER_GROUP;
            pending.stats.argument_records = layout.slots;
            pending.stats.indirect_calls = compact.as_ref().map_or(layout.residents, |draw| {
                draw.plan.legacy_calls + pending.stats.compact_calls
            });
            pending.stats.argument_bytes = layout.argument_bytes();
            pending.stats.request_slots = layout.slots - layout.residents;
            pending.stats.table_bytes_uploaded = if cached.is_some() {
                0
            } else {
                layout.table_bytes()
            };
            pending.stats.table_gpu_bytes =
                layout.table_bytes() + gpu::PARAM_BYTES + pending.stats.compact_config_bytes;
            pending.stats.output_gpu_bytes = layout.argument_bytes()
                + layout.feedback_bytes()
                + pending.stats.compact_index_bytes
                + pending.stats.compact_argument_bytes;
            pending.stats.staging_high_water = gpu::PARAM_BYTES
                + pending.stats.table_bytes_uploaded
                + pending.stats.compact_config_bytes;
            #[cfg(test)]
            let mut readback = readback;
            #[cfg(test)]
            if diagnostic {
                let captured = readback
                    .take()
                    .ok_or_else(|| super::streaming::stream_error(SessionError::FrameState))?;
                pending.stats.readback_gpu_bytes = captured.bytes();
                pending.arguments = Some(ClusterArgumentTicket {
                    stamp,
                    readback: captured,
                    expected: (0..layout.residents)
                        .map(|slot| oracle::direct_args(&table, input.view.vp, slot))
                        .collect(),
                });
                state.capture_arguments = false;
            }
            if let (Some(readback), Some(permit), Some(rows)) = (readback, permit, &table.feedback)
            {
                pending.ticket = Some(FeedbackTicket {
                    id: FeedbackId {
                        frame: stamp.frame,
                        attempt: stamp.attempt,
                        slot: permit.slot,
                        generation: permit.generation,
                    },
                    stamp,
                    readback,
                    words: layout.report_words,
                    dictionary: rows.dictionary.clone(),
                });
                pending.sampled = true;
                pending.stats.feedback_effective = ClusterFeedback::Desktop;
                pending.stats.feedback_reason = ClusterReason::None;
                pending.stats.readback_gpu_bytes = layout.feedback_bytes();
            } else if sample && !feedback {
                pending.stats.feedback_reason = failure;
            }
            if sample && table.feedback.is_none() {
                pending.sampled = true;
            }
            if table.feedback.is_none() {
                pending.cache = Some(Cache {
                    stamp,
                    table: table.clone(),
                    buffer: input_lease,
                    cpu_bytes,
                    stats: pending.stats,
                    motion,
                });
            }
            return Ok(Some(ClusterPlan::indirect(
                table, execution, arguments, compact,
            )));
        }
        pending.stats.reason = failure;
        Ok(None)
    }

    fn cluster_table(
        &self,
        frame: &Input<'_>,
        stamp: FrameStamp,
        options: ClusterOptions,
        feedback: bool,
        batch_kind: impl Fn(&Renderer, &Batch) -> Option<bool>,
        stats: &mut ClusterStats,
    ) -> Result<Arc<table::ClusterTable>, ClusterReason> {
        let stream = self.streaming.as_ref().ok_or(ClusterReason::NoSession)?;
        let (session, geometry, textures) =
            stream.cluster_inputs().ok_or(ClusterReason::NoSession)?;
        let cut = frame.cut.ok_or(ClusterReason::NoEligibleBatches)?;
        let batch_count = self.draw_batches.len();
        if batch_count > options.max_slots() as usize * 4 {
            return Err(ClusterReason::Limit);
        }
        let eligible_bytes = batch_count as u64;
        let _eligible_charge = session
            .reserve_cluster_table(stamp.frame.device_generation, eligible_bytes)
            .map_err(|_| ClusterReason::Budget)?;
        let mut eligible = Vec::new();
        eligible
            .try_reserve_exact(batch_count)
            .map_err(|_| ClusterReason::Budget)?;
        if eligible.capacity() > batch_count {
            return Err(ClusterReason::Budget);
        }
        for batch in &self.draw_batches {
            let kind = batch_kind(self, batch);
            match kind {
                Some(true) => stats.cluster_batches += 1,
                Some(false) => stats.direct_batches += 1,
                None => (),
            }
            eligible.push(kind == Some(true));
        }
        let input = table::TableInput {
            scene: frame.scene,
            draws: &self.draws,
            batches: &self.draw_batches,
            mirrors: &self.mirrors,
            levels: &self.lod_levels,
            cut,
            geometry,
            textures,
            sampled: &|texture| stream.cluster_sampled(texture),
            stamp,
            feedback,
        };
        let cost = table::count(&input, &options, &eligible)?;
        if options.mode() == ClusterMode::Auto && cost.resident_slots < options.min_slots() {
            return Err(ClusterReason::BelowThreshold);
        }
        if cost.cpu_bytes + eligible_bytes > options.max_bytes() {
            return Err(ClusterReason::Limit);
        }
        let charge = session
            .reserve_cluster_table(stamp.frame.device_generation, cost.cpu_bytes)
            .map_err(|_| ClusterReason::Budget)?;
        let frozen = table::build(&input, cost, charge, &eligible)?;
        stats.resident_slots = cost.resident_slots;
        stats.placements = frozen.placements.len() as u32;
        stats.page_reads = frozen.pages.len() as u32;
        stats.table_bytes_built = cost.cpu_bytes;
        stats.triangle_upper_bound = frozen
            .slots
            .iter()
            .map(|slot| u64::from(slot.meshlet.index_count / 3))
            .sum();
        Ok(frozen)
    }
}

#[derive(Clone)]
struct Cache {
    stamp: FrameStamp,
    table: Arc<table::ClusterTable>,
    buffer: crate::streaming::session::ResidentLease,
    cpu_bytes: u64,
    stats: ClusterStats,
    motion: Option<MotionIdentity>,
}

#[derive(Clone)]
struct MotionIdentity {
    resource_revision: u64,
    instance_revision: u64,
    cut: Weak<ResidentCut>,
    draws: usize,
}

impl MotionIdentity {
    fn capture(
        scene: &Scene,
        cut: &ResidentCut,
        geometry: &GeometryRuntime,
        draws: usize,
    ) -> Option<Self> {
        let resource_revision = scene.resource_revision;
        let instance_revision = scene.instance_data_revision()?;
        let active = geometry.cut_snapshot();
        (resource_revision < u64::MAX && std::ptr::eq(cut, active.as_ref())).then(|| Self {
            resource_revision,
            instance_revision,
            cut: Arc::downgrade(&active),
            draws,
        })
    }

    fn matches(
        &self,
        scene: &Scene,
        cut: &ResidentCut,
        geometry: &GeometryRuntime,
        draws: usize,
    ) -> bool {
        self.resource_revision == scene.resource_revision
            && Some(self.instance_revision) == scene.instance_data_revision()
            && self.draws == draws
            && self.cut.upgrade().is_some_and(|prior| {
                std::ptr::eq(cut, prior.as_ref()) && std::ptr::eq(cut, geometry.cut())
            })
    }
}

impl Cache {
    fn matches(
        &self,
        mut live: FrameStamp,
        draws: &[crate::draw_list::DrawItem],
        batches: usize,
        scene: &Scene,
    ) -> bool {
        if live.frame.owner != self.stamp.frame.owner
            || live.frame.device_generation != self.stamp.frame.device_generation
        {
            return false;
        }
        live.frame = self.stamp.frame;
        live.attempt = self.stamp.attempt;
        self.stamp == live
            && self.table.batches.len() == batches
            && self.table.placements.iter().all(|placement| {
                draws.get(placement.draw as usize).is_some_and(|draw| {
                    draw.node == placement.key.node().index()
                        && scene
                            .placement(placement.key.node(), placement.ordinal)
                            .is_some_and(|live| {
                                live.key == Some(placement.key)
                                    && live.population_revision
                                        == Some(placement.population_revision)
                                    && live.model == placement.model
                                    && live.tint == placement.tint
                            })
                })
            })
    }

    fn matches_motion(
        &self,
        renderer: &Renderer,
        frame: &Input<'_>,
        stamp: FrameStamp,
        kind: impl Fn(&Renderer, &Batch) -> Option<bool>,
    ) -> bool {
        let (Some(identity), Some(cut), Some(streaming)) =
            (&self.motion, frame.cut, &renderer.streaming)
        else {
            return false;
        };
        let Some((_, geometry, textures)) = streaming.cluster_inputs() else {
            return false;
        };
        if !matches_motion_stamp(self.stamp, stamp)
            || !identity.matches(frame.scene, cut, geometry, renderer.draws.len())
        {
            return false;
        }
        let input = table::TableInput {
            scene: frame.scene,
            draws: &renderer.draws,
            batches: &renderer.draw_batches,
            mirrors: &renderer.mirrors,
            levels: &renderer.lod_levels,
            cut,
            geometry,
            textures,
            sampled: &|texture| streaming.cluster_sampled(texture),
            stamp,
            feedback: false,
        };
        table::matches_resident(&input, &self.table, self.stats.direct_batches, |batch| {
            kind(renderer, batch)
        })
    }

    fn populate(&self, stats: &mut ClusterStats) {
        stats.cluster_batches = self.stats.cluster_batches;
        stats.direct_batches = self.stats.direct_batches;
        stats.placements = self.stats.placements;
        stats.page_reads = self.stats.page_reads;
        stats.resident_slots = self.stats.resident_slots;
        stats.triangle_upper_bound = self.stats.triangle_upper_bound;
        stats.table_cache_hit = true;
    }
}

fn matches_motion_stamp(prior: FrameStamp, mut live: FrameStamp) -> bool {
    // These differences are local to the immutable resident table lookup.
    // The submitted frame and all observations use the original live stamp.
    live.frame.serial = prior.frame.serial;
    live.attempt = prior.attempt;
    live.revision = prior.revision;
    live.view_projection_bits = prior.view_projection_bits;
    prior == live
}

fn oracle_plan(
    table: Arc<table::ClusterTable>,
    vp: engine_core::glam::Mat4,
    pending: &mut Pending,
) -> ClusterPlan {
    pending.stats.effective = ClusterMode::CpuOracle;
    pending.stats.oracle_retained = Some(
        (0..table.slots.len() as u32)
            .map(|slot| oracle::direct_args(&table, vp, slot)[1])
            .sum(),
    );
    ClusterPlan::oracle(table, vp)
}

fn needs_report(prior: Option<FrameStamp>, stamp: FrameStamp) -> bool {
    let Some(mut prior) = prior else { return true };
    let elapsed = stamp.frame.serial.saturating_sub(prior.frame.serial);
    let frontier_changed =
        prior.cut != stamp.cut || prior.texture_revision != stamp.texture_revision;
    prior.frame = stamp.frame;
    prior.attempt = stamp.attempt;
    frontier_changed || (elapsed >= 4 && prior != stamp)
}
