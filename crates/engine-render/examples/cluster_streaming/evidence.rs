use std::time::Instant;

use engine_render::streaming::cluster::{
    ClusterFeedback, ClusterMode, ClusterOptions, ClusterReason, ClusterStats,
};
use engine_render::streaming::session::FrameId;
use engine_render::{FrameOutcome, RenderStats};

use crate::Result;
use crate::allocations::{Requests, Scope};
use crate::cli::Options;
use crate::playback::{Player, WAIT, remaining, wait_gpu, wait_until};
use crate::workload::Workload;

struct Sample {
    render: RenderStats,
    cpu: u128,
    cluster: Option<ClusterStats>,
    allocation: Option<Requests>,
}

#[derive(Default)]
pub struct Evidence {
    frame: Option<FrameId>,
    observation: Option<FrameId>,
    stats: Option<ClusterStats>,
    draw: Option<RenderStats>,
    desktop: bool,
    first_drawable: bool,
}

impl Evidence {
    pub fn visible(&self) -> bool {
        self.draw.is_some_and(|stats| stats.draw_calls > 0)
    }

    pub fn desktop_observed(&self) -> bool {
        self.desktop
    }

    pub fn observe(&mut self, player: &Player, phase: &str) {
        self.stats = player.engine.cluster_stats();
        let Some(stats) = self.stats else { return };
        if let Some(frame) = stats.frame
            && self.frame != Some(frame)
        {
            self.frame = Some(frame);
            print_cluster(phase, frame, stats);
        }
        if let Some(sample) = stats.observation
            && self.observation != Some(sample.frame)
        {
            self.observation = Some(sample.frame);
            self.desktop |=
                stats.feedback_requested == ClusterFeedback::Desktop && stats.feedback.copies > 0;
            println!(
                "observation\tphase={phase}\torigin_owner={:?}\torigin_generation={}\torigin_frame={}\ttested={:?}\tretained={:?}\trequest_bits={}\tmap_frames={:?}\tmap_ns={:?}\tcluster_gpu_ns={:?}",
                sample.frame.owner,
                sample.frame.device_generation,
                sample.frame.serial,
                sample.tested,
                sample.retained,
                sample.request_bits,
                sample.map_latency_frames,
                sample.map_latency.map(|d| d.as_nanos()),
                sample.gpu_interval.map(|d| d.as_nanos()),
            );
        }
    }

    pub fn drain(&mut self, player: &mut Player, phase: &str) -> Result<()> {
        let start = Instant::now();
        let deadline = start + WAIT;
        let submissions = player.engine.submissions();
        self.draw = None;
        loop {
            remaining(deadline, phase)?;
            let outcome = player.tick(phase)?;
            if let FrameOutcome::Rendered(frame) = &outcome {
                self.draw = Some(*frame);
                if !self.first_drawable && frame.draw_calls > 0 {
                    self.first_drawable = true;
                    println!(
                        "first_drawable\tphase={phase}\tframe={}\tsince_install_start_ns={}",
                        player.engine.submissions(),
                        player.started.elapsed().as_nanos()
                    );
                }
            }
            self.observe(player, phase);
            if player.is_idle(&outcome) {
                println!(
                    "phase\tphase={phase}\tsettle_ns={}\tsubmissions={}",
                    start.elapsed().as_nanos(),
                    player.engine.submissions() - submissions,
                );
                player.summary(phase);
                player.reads(phase);
                return Ok(());
            }
            if !matches!(outcome, FrameOutcome::Rendered(_)) {
                wait_until(&player.engine, deadline, phase)?;
            }
        }
    }

    pub fn validate(&self, opt: &Options) -> Result<()> {
        if !self.visible() {
            return Err("no accepted visible draws at the final checkpoint".into());
        }
        if let Some(reason) = opt.fallback
            && !self.stats.is_some_and(|s| {
                s.frame.is_some()
                    && s.requested == opt.cluster.mode()
                    && s.effective == ClusterMode::Direct
                    && s.reason == reason
                    && s.cluster_batches == 0
                    && s.indirect_calls == 0
                    && s.argument_records == 0
                    && s.workgroups == 0
            })
        {
            return Err(
                format!("required direct fallback {reason:?}, got {:?}", self.stats).into(),
            );
        }
        if let Some(mode) = opt.require {
            let matched = match (mode, self.stats.filter(|s| s.frame.is_some())) {
                (ClusterMode::Direct, None) => opt.cluster == ClusterOptions::default(),
                (ClusterMode::Direct, Some(s)) => s.effective == mode && s.indirect_calls == 0,
                (ClusterMode::CpuOracle, Some(s)) => {
                    s.effective == mode
                        && s.cluster_batches > 0
                        && s.oracle_retained.is_some_and(|count| count > 0)
                        && s.indirect_calls == 0
                }
                (ClusterMode::Indirect, Some(s)) => valid_indirect(s),
                _ => false,
            };
            if !matched {
                return Err(format!("required effective {mode:?}, got {:?}", self.stats).into());
            }
        }
        if opt.require_all
            && !self
                .stats
                .is_some_and(|s| s.cluster_batches > 0 && s.direct_batches == 0)
        {
            return Err(format!("required all batches clustered, got {:?}", self.stats).into());
        }
        Ok(())
    }

    pub fn measure(
        &mut self,
        player: &mut Player,
        work: &mut Workload,
        opt: &Options,
    ) -> Result<()> {
        for sample in 0..opt.warmup {
            work.sample(player, opt.trace, sample)?;
            self.next_frame(player, opt)?;
        }
        wait_gpu(&player.engine)?;
        let scratch_before = player.engine.renderer().scratch_growth_events();
        let start = Instant::now();
        let mut samples = Vec::with_capacity(opt.frames as usize);
        for sample in 0..opt.frames {
            work.sample(player, opt.trace, sample)?;
            samples.push(self.next_frame(player, opt)?);
        }
        let encoding_complete = start.elapsed();
        wait_gpu(&player.engine)?;
        let completed = start.elapsed();
        println!(
            "timing_batch\tsamples={}\twarmup={}\twall_render_submit_ns={}\twall_render_submit_complete_ns={}\tfinal_wait_ns={}\ttiming_scope=cpu-and-completion\twhole_gpu_span=NOT_MEASURED",
            opt.frames,
            opt.warmup,
            encoding_complete.as_nanos(),
            completed.as_nanos(),
            completed.saturating_sub(encoding_complete).as_nanos()
        );
        if opt.allocations {
            let scratch_growth = player.engine.renderer().scratch_growth_events() - scratch_before;
            println!("scratch_growth\tbefore_measured={scratch_before}\tmeasured={scratch_growth}");
        }
        let mut printed_observation = self.observation;
        for (index, sample) in samples.into_iter().enumerate() {
            let Sample {
                render,
                cpu,
                cluster,
                allocation,
            } = sample;
            if let Some(counts) = allocation {
                println!(
                    "allocation\tindex={index}\talloc={}\trealloc={}\tbytes={}",
                    counts.alloc, counts.realloc, counts.bytes
                );
            }
            println!(
                "timing\tindex={index}\tcpu_render_ns={cpu}\tencode_ns={}\tsubmit_ns={}\tdraws={}\ttriangles_or_upper_bound={}\tstaging_bytes={}\tgpu_main_previous_ns={:?}",
                render.encode_time.as_nanos(),
                render.submit_time.as_nanos(),
                render.draw_calls,
                render.triangles,
                render.upload_bytes,
                render.gpu_main_pass_time.map(|time| time.as_nanos())
            );
            if let Some(cluster) = cluster
                && let Some(frame) = cluster.frame
            {
                print_cluster("measured", frame, cluster);
                if let Some(obs) = cluster.observation
                    && printed_observation != Some(obs.frame)
                {
                    printed_observation = Some(obs.frame);
                    println!(
                        "timed_observation\tindex={index}\torigin_frame={}\ttested={:?}\tretained={:?}\tbits={}\tgpu_cluster_ns={:?}",
                        obs.frame.serial,
                        obs.tested,
                        obs.retained,
                        obs.request_bits,
                        obs.gpu_interval.map(|d| d.as_nanos())
                    );
                }
            }
        }
        self.observe(player, "measured-complete");
        player.summary("measured");
        player.reads("measured");
        Ok(())
    }

    fn next_frame(&mut self, player: &mut Player, opt: &Options) -> Result<Sample> {
        let deadline = Instant::now() + WAIT;
        player.engine.request_frame();
        loop {
            remaining(deadline, "sample frame")?;
            let begin = Instant::now();
            let scope = opt.allocations.then(Scope::start);
            let outcome = player.engine.render_frame(player.started.elapsed())?;
            let allocation = scope.map(Scope::finish);
            let cpu = begin.elapsed().as_nanos();
            if let FrameOutcome::Rendered(render) = outcome {
                self.draw = Some(render);
                self.stats = player.engine.cluster_stats();
                self.desktop |= self.stats.is_some_and(|s| {
                    s.feedback_requested == ClusterFeedback::Desktop
                        && s.feedback.copies > 0
                        && s.observation.is_some()
                });
                self.validate(opt)?;
                return Ok(Sample {
                    render,
                    cpu,
                    cluster: self.stats,
                    allocation,
                });
            }
            wait_until(&player.engine, deadline, "sample frame")?;
        }
    }
}

fn valid_indirect(stats: ClusterStats) -> bool {
    stats.effective == ClusterMode::Indirect
        && stats.cluster_batches > 0
        && stats.indirect_calls > 0
        && if stats.compact_calls == 0 {
            stats.indirect_calls == stats.resident_slots
        } else {
            stats.compact_reason == ClusterReason::None
                && stats.indirect_calls >= stats.compact_calls
                && stats.indirect_calls < stats.resident_slots
                && stats.compact_argument_bytes == u64::from(stats.compact_calls) * 20
                && stats.compact_dispatches != 0
                && stats.compact_config_bytes != 0
                && stats.compact_index_bytes != 0
        }
        && stats.resident_slots.checked_add(stats.request_slots) == Some(stats.argument_records)
        && stats.workgroups > 0
        && stats.argument_bytes == u64::from(stats.argument_records) * 20
}

fn print_cluster(phase: &str, frame: FrameId, s: ClusterStats) {
    println!(
        "cluster\tphase={phase}\towner={:?}\tgeneration={}\tframe={}\tcut={}\trequested={:?}\teffective={:?}\treason={:?}\tfeedback_requested={:?}\tfeedback_effective={:?}\tfeedback_reason={:?}\tcluster_batches={}\tdirect_batches={}\tplacements={}\tunique_pages={}\tslots={}\trequest_slots={}\tworkgroups={}\targs={}\tindirect_calls={}\targ_bytes={}\ttriangle_upper={}\toracle_retained={:?}\tcache_hit={}\ttable_made={}\ttable_uploaded={}\tstaging_peak={}\ttable_gpu={}\toutput_gpu={}\treadback_gpu={}\tcompact_reason={:?}\tcompact_calls={}\tcompact_dispatches={}\tcompact_reused={}\tcompact_config={}\tcompact_indices={}\tcompact_args={}\tcompact_cpu={}",
        frame.owner,
        frame.device_generation,
        frame.serial,
        s.cut_epoch,
        s.requested,
        s.effective,
        s.reason,
        s.feedback_requested,
        s.feedback_effective,
        s.feedback_reason,
        s.cluster_batches,
        s.direct_batches,
        s.placements,
        s.page_reads,
        s.resident_slots,
        s.request_slots,
        s.workgroups,
        s.argument_records,
        s.indirect_calls,
        s.argument_bytes,
        s.triangle_upper_bound,
        s.oracle_retained,
        s.table_cache_hit,
        s.table_bytes_built,
        s.table_bytes_uploaded,
        s.staging_high_water,
        s.table_gpu_bytes,
        s.output_gpu_bytes,
        s.readback_gpu_bytes,
        s.compact_reason,
        s.compact_calls,
        s.compact_dispatches,
        s.compact_scratch_reused,
        s.compact_config_bytes,
        s.compact_index_bytes,
        s.compact_argument_bytes,
        s.compact_cpu_bytes,
    );
    let f = s.feedback;
    println!(
        "feedback\tphase={phase}\tframe={}\tcopies={}\tcopy_bytes={}\tbusy={}\tfailed={}\toverflow={}\tcanceled={}\tstale={}\thints={}\tmatching_reads={}\tmatching_bytes={}\tdelivered={}\tdelivered_bytes={}\tpublished={}\tpublished_bytes={}",
        frame.serial,
        f.copies,
        f.copy_bytes,
        f.busy,
        f.failed,
        f.overflow,
        f.canceled,
        f.stale,
        f.hints_accepted,
        f.matching_reads,
        f.matching_read_bytes,
        f.delivered,
        f.delivered_bytes,
        f.published,
        f.published_bytes,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn required_indirect_distinguishes_draws_from_request_only_arguments() {
        let mut stats = ClusterStats::default();
        stats.effective = ClusterMode::Indirect;
        stats.cluster_batches = 2;
        stats.resident_slots = 400;
        stats.request_slots = 400;
        stats.argument_records = 800;
        stats.indirect_calls = 400;
        stats.argument_bytes = 16000;
        stats.workgroups = 13;
        assert!(valid_indirect(stats));

        let mut invalid = stats;
        invalid.indirect_calls = 800;
        assert!(!valid_indirect(invalid));
        invalid = stats;
        invalid.argument_records = 400;
        invalid.argument_bytes = 8000;
        assert!(!valid_indirect(invalid));
        invalid = stats;
        invalid.resident_slots = u32::MAX;
        invalid.indirect_calls = u32::MAX;
        assert!(!valid_indirect(invalid));
        invalid = stats;
        invalid.argument_bytes = 8000;
        assert!(!valid_indirect(invalid));
    }
}
