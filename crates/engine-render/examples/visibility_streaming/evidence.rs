use std::time::Instant;

use engine_render::streaming::cluster::{ClusterMode, ClusterStats};
use engine_render::streaming::geometry::{GeometryIndex, GeometryInfo};
use engine_render::streaming::texture::ResidentImage;
use engine_render::visibility::{
    FramePlan, FrameProduct, FrameProductKind, FrameTime, VisibilityMode, VisibilityReason,
    VisibilityStats,
};
use engine_render::wgpu::{TextureAspect, TextureFormat, TextureUsages};
use engine_render::{Engine, FrameOutcome, RenderStats};

use crate::playback::{Player, WAIT, remaining, wait_gpu, wait_until};
use crate::{Result, cli::Options};

#[derive(PartialEq)]
pub struct Stable {
    cut: Vec<GeometryInfo>,
    images: Vec<ResidentImage>,
    geometry_submitted: Option<u64>,
    texture_submitted: Option<u64>,
}

impl Stable {
    pub fn capture(
        player: &Player,
        options: &Options,
        index: Option<&GeometryIndex>,
    ) -> Result<Self> {
        let snapshot = Self::read(player)?;
        if let Some(index) = index
            && (index.meshes().len() != snapshot.cut.len()
                || snapshot.cut.iter().any(|mesh| {
                    mesh.active_pages == 0 || mesh.missing_pages != 0 || mesh.fallback.is_some()
                }))
        {
            return Err(format!("incomplete cut: {:?}", snapshot.cut).into());
        }
        if let Some(pages) = options.pages
            && snapshot
                .cut
                .iter()
                .map(|mesh| u64::from(mesh.active_pages))
                .sum::<u64>()
                != u64::from(pages)
        {
            return Err(format!("expected {pages} active pages, got {:?}", snapshot.cut).into());
        }
        if let Some(mip) = options.mip
            && snapshot.images.iter().any(|image| image.source_base != mip)
        {
            return Err(format!("expected submitted mip {mip}, got {:?}", snapshot.images).into());
        }
        Ok(snapshot)
    }

    fn read(player: &Player) -> Result<Self> {
        let images = player
            .instance
            .textures()
            .iter()
            .map(|&texture| {
                player
                    .engine
                    .resident_info(texture)
                    .and_then(|info| info.image)
                    .filter(|image| image.visible_use)
                    .ok_or("missing submitted use of the resident material texture")
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        if images.is_empty() {
            return Err("expected a real streamed material texture".into());
        }
        Ok(Self {
            cut: player.geometry(),
            images,
            geometry_submitted: player
                .engine
                .geometry_stats()
                .map(|stats| stats.submitted_bytes),
            texture_submitted: player
                .engine
                .texture_stats()
                .map(|stats| stats.submitted_bytes),
        })
    }

    pub fn report(&self) {
        for (index, image) in self.images.iter().enumerate() {
            println!(
                "material\ttexture={index}\tmip={}\tlevels={}\tallocation={:?}\tepoch={}\tformat={:?}\tencoding={:?}",
                image.source_base,
                image.mip_count,
                image.allocation,
                image.view_epoch,
                image.format,
                image.encoding
            );
        }
        println!(
            "settled_stream\tgeometry_submitted={:?}\ttexture_submitted={:?}",
            self.geometry_submitted, self.texture_submitted
        );
    }

    pub fn check_frame(&self, frame: Accepted) -> Result<()> {
        if let Some(plan) = frame.plan
            && self.cut.iter().any(|mesh| mesh.cut_epoch != plan.cut_epoch)
        {
            return Err("accepted frame does not reference the settled cut".into());
        }
        Ok(())
    }

    fn check(&self, player: &Player) -> Result<()> {
        if &Self::read(player)? != self {
            return Err(
                "cut, resident material or stream uploads changed during the fixed workload".into(),
            );
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
pub struct Accepted {
    plan: Option<FramePlan>,
    visibility: Option<VisibilityStats>,
    cluster: Option<ClusterStats>,
}

pub fn accepted(engine: &Engine, options: &Options) -> Result<Accepted> {
    let actual = Accepted {
        plan: engine.frame_plan(),
        visibility: engine.visibility_stats(),
        cluster: engine.cluster_stats(),
    };
    let (mode, input) = match (actual.plan, actual.visibility) {
        (None, None) if options.mode == VisibilityMode::Disabled => (
            VisibilityMode::Disabled,
            actual
                .cluster
                .map_or(ClusterMode::Direct, |stats| stats.effective),
        ),
        (Some(plan), Some(stats)) => {
            check_plan(plan, stats, options)?;
            (stats.effective, stats.input)
        }
        _ => {
            return Err(
                "accepted frame is missing its expected plan or visibility statistics".into(),
            );
        }
    };
    if !matches_requirements(
        options,
        mode,
        input,
        actual.visibility.map(|stats| stats.reason),
    ) {
        return Err(format!(
            "required accepted mode/input or fallback unavailable: {mode:?}, {input:?}, {:?}",
            actual.visibility
        )
        .into());
    }
    if let Some(cluster) = actual.cluster
        && (cluster.frame.is_none()
            || actual
                .plan
                .is_some_and(|plan| Some(plan.frame) != cluster.frame)
            || cluster.effective != input
            || cluster.requested != options.input)
    {
        return Err("cluster evidence is from a different frame or draw strategy".into());
    }
    match (input, actual.cluster) {
        (ClusterMode::Direct, _) => {}
        (ClusterMode::CpuOracle, Some(cluster))
            if cluster.oracle_retained.is_some_and(|draws| draws > 0)
                && cluster.indirect_calls == 0
                && actual
                    .visibility
                    .filter(|s| s.effective == VisibilityMode::Visibility)
                    .is_none_or(|s| cluster.oracle_retained == Some(s.draws)) => {}
        (ClusterMode::Indirect, Some(cluster))
            if cluster.workgroups > 0
                && cluster.indirect_calls > 0
                && cluster.indirect_calls == cluster.resident_slots
                && cluster.resident_slots.checked_add(cluster.request_slots)
                    == Some(cluster.argument_records)
                && cluster.argument_bytes == u64::from(cluster.argument_records) * 20
                && actual
                    .visibility
                    .filter(|s| s.effective == VisibilityMode::Visibility)
                    .is_none_or(|s| cluster.indirect_calls == s.draws) => {}
        _ => {
            return Err(
                "accepted cluster diagnostics do not prove the active draw strategy".into(),
            );
        }
    }
    Ok(actual)
}

fn matches_requirements(
    options: &Options,
    mode: VisibilityMode,
    input: ClusterMode,
    reason: Option<VisibilityReason>,
) -> bool {
    options.required.is_none_or(|required| mode == required)
        && options
            .required_input
            .is_none_or(|required| input == required)
        && options
            .fallback
            .is_none_or(|required| mode == VisibilityMode::Forward && reason == Some(required))
}

fn check_plan(plan: FramePlan, stats: VisibilityStats, options: &Options) -> Result<()> {
    let extent = [options.size.0, options.size.1];
    if stats.frame != plan.frame
        || stats.attempt != plan.attempt
        || stats.requested != options.mode
        || plan.allocation != extent
        || plan.output != extent
        || plan.content != [0, 0, extent[0], extent[1]]
        || plan.samples != options.samples
    {
        return Err(
            "accepted frame identity, extent, samples or mode do not match the request".into(),
        );
    }
    let color = plan
        .product(FrameProductKind::SceneColor)
        .ok_or("accepted plan has no scene color")?;
    if color.frame != plan.frame
        || color.attempt != plan.attempt
        || color.version != plan.output_id
        || color.extent != extent
        || color.content != plan.content
        || color.format != plan.format
        || !color.usage.contains(TextureUsages::RENDER_ATTACHMENT)
    {
        return Err("accepted scene color metadata does not match its plan".into());
    }
    let id = plan.product(FrameProductKind::Id);
    let depth = plan.product(FrameProductKind::Depth);
    if stats.effective == VisibilityMode::Visibility {
        let id = id.ok_or("accepted visibility frame has no identifier product")?;
        let depth = depth.ok_or("accepted visibility frame has no depth product")?;
        check_attachment(id, plan, TextureFormat::Rg32Uint, TextureAspect::All)?;
        check_attachment(
            depth,
            plan,
            TextureFormat::Depth32Float,
            TextureAspect::DepthOnly,
        )?;
        let attachments = u64::from(extent[0])
            .checked_mul(u64::from(extent[1]))
            .and_then(|pixels| pixels.checked_mul(12));
        if id.allocation == depth.allocation
            || stats.reason != VisibilityReason::None
            || stats.slots == 0
            || stats.pages == 0
            || stats.draws == 0
            || stats.draws > stats.slots
            || Some(stats.attachment_bytes) != attachments
            || stats.table_bytes != 176 * u64::from(stats.slots)
            || stats.index_bytes == 0
            || !stats.index_bytes.is_multiple_of(4)
            || stats.table_bytes.checked_add(stats.index_bytes) != Some(stats.upload_bytes)
            || stats.readback_bytes != 0
        {
            return Err(
                format!("invalid accepted visibility work or resource bytes: {stats:?}").into(),
            );
        }
    } else if id.is_some()
        || stats.attachment_bytes != 0
        || stats.table_bytes != 0
        || stats.index_bytes != 0
        || stats.upload_bytes != 0
        || stats.readback_bytes != 0
    {
        return Err("forward frame reported visibility products or work".into());
    }
    Ok(())
}

fn check_attachment(
    product: FrameProduct,
    plan: FramePlan,
    format: TextureFormat,
    aspect: TextureAspect,
) -> Result<()> {
    if product.frame != plan.frame
        || product.attempt != plan.attempt
        || product.version != plan.output_id
        || product.extent != plan.allocation
        || product.content != plan.content
        || product.samples != 1
        || product.format != format
        || product.aspect != aspect
        || !product
            .usage
            .contains(TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING)
        || !product.allocation.is_some_and(|allocation| {
            allocation.serial > 0
                && allocation.owner == plan.frame.owner
                && allocation.device_generation == plan.frame.device_generation
        })
    {
        return Err(format!("invalid accepted {format:?} product: {product:?}").into());
    }
    Ok(())
}

impl Accepted {
    pub fn report(self, phase: &str) -> Result<()> {
        if let (Some(plan), Some(stats)) = (self.plan, self.visibility) {
            let traffic = stats
                .attachment_bytes
                .checked_mul(2)
                .ok_or("logical store/load size overflow")?;
            println!(
                "accepted\tphase={phase}\towner={:?}\tgeneration={}\tframe={}\tattempt={}\toutput_id={}\tcut={}\twidth={}\theight={}\tsamples={}\trequested={:?}\teffective={:?}\treason={:?}\tinput={:?}\tslots={}\tdraws={}\tpages={}\ttriangle_upper={}\tattachment_bytes={}\tlogical_store_load_bytes={traffic}\ttable_bytes={}\tsequence_bytes={}\tvisibility_upload={}\treadback_bytes={}",
                plan.frame.owner,
                plan.frame.device_generation,
                plan.frame.serial,
                plan.attempt,
                plan.output_id,
                plan.cut_epoch,
                plan.output[0],
                plan.output[1],
                plan.samples,
                stats.requested,
                stats.effective,
                stats.reason,
                stats.input,
                stats.slots,
                stats.draws,
                stats.pages,
                stats.triangles,
                stats.attachment_bytes,
                stats.table_bytes,
                stats.index_bytes,
                stats.upload_bytes,
                stats.readback_bytes
            );
            for kind in [
                FrameProductKind::SceneColor,
                FrameProductKind::Depth,
                FrameProductKind::Id,
            ] {
                if let Some(product) = plan.product(kind) {
                    println!(
                        "product\tphase={phase}\tkind={kind:?}\towner={:?}\tgeneration={}\tframe={}\tattempt={}\tversion={}\tallocation={:?}\twidth={}\theight={}\tformat={:?}\tusage={:?}",
                        product.frame.owner,
                        product.frame.device_generation,
                        product.frame.serial,
                        product.attempt,
                        product.version,
                        product.allocation,
                        product.extent[0],
                        product.extent[1],
                        product.format,
                        product.usage
                    );
                }
            }
            let timing = plan.timing;
            for (kind, value) in [
                ("sampled", timing.sampled),
                ("submitted", timing.submitted),
                ("completed", timing.completed),
                ("exact_gpu_interval", timing.gpu_interval),
            ] {
                phase_time(phase, kind, value);
            }
        } else {
            println!("accepted\tphase={phase}\teffective=Disabled\tplan=absent");
        }
        if let Some(cluster) = self.cluster {
            println!(
                "cluster\tphase={phase}\tframe={:?}\trequested={:?}\teffective={:?}\treason={:?}\tresident_slots={}\trequest_slots={}\tworkgroups={}\tindirect_calls={}\targument_records={}\targument_bytes={}\toracle_retained={:?}\ttable_gpu={}\toutput_gpu={}\tstaging_peak={}",
                cluster.frame,
                cluster.requested,
                cluster.effective,
                cluster.reason,
                cluster.resident_slots,
                cluster.request_slots,
                cluster.workgroups,
                cluster.indirect_calls,
                cluster.argument_records,
                cluster.argument_bytes,
                cluster.oracle_retained,
                cluster.table_gpu_bytes,
                cluster.output_gpu_bytes,
                cluster.staging_high_water
            );
        }
        Ok(())
    }
}

fn phase_time(phase: &str, kind: &str, value: Option<FrameTime>) {
    if let Some(value) = value {
        println!(
            "clock\tphase={phase}\tkind={kind}\tns={}\tdomain={:?}\tsource={:?}",
            value.nanos, value.clock, value.source
        );
    } else {
        println!("clock\tphase={phase}\tkind={kind}\tns=NOT_MEASURED");
    }
}

pub fn measure(player: &mut Player, options: &Options, stable: &Stable) -> Result<()> {
    let initial = accepted(&player.engine, options)?;
    stable.check_frame(initial)?;
    for _ in 0..options.warmup {
        next(player, options, initial)?;
    }
    wait_gpu(&player.engine)?;
    stable.check(player)?;
    let mut samples = Vec::with_capacity(options.frames as usize);
    let start = Instant::now();
    for _ in 0..options.frames {
        samples.push(next(player, options, initial)?);
    }
    let encoded = start.elapsed();
    wait_gpu(&player.engine)?;
    let completed = start.elapsed();
    println!(
        "timing_batch\tsamples={}\twarmup={}\twall_render_submit_ns={}\twall_render_submit_complete_ns={}\tfinal_wait_ns={}\tvisibility_preflight_ns=NOT_MEASURED\twhole_gpu_span=NOT_MEASURED\tscope=cpu-and-batch-completion",
        options.frames,
        options.warmup,
        encoded.as_nanos(),
        completed.as_nanos(),
        completed.saturating_sub(encoded).as_nanos()
    );
    for (index, (wall, render, frame)) in samples.into_iter().enumerate() {
        println!(
            "timing\tindex={index}\tcpu_render_ns={wall}\tencode_ns={}\tsubmit_ns={}\tdraws={}\ttriangles_or_upper_bound={}\tstaging_bytes={}\tgpu_main_lagged_latest_ns={:?}",
            render.encode_time.as_nanos(),
            render.submit_time.as_nanos(),
            render.draw_calls,
            render.triangles,
            render.upload_bytes,
            render.gpu_main_pass_time.map(|time| time.as_nanos())
        );
        frame.report("measured")?;
    }
    stable.check(player)?;
    accepted(&player.engine, options)?.report("batch-complete")?;
    player.summary("measured");
    player.reads("measured");
    Ok(())
}

fn next(
    player: &mut Player,
    options: &Options,
    initial: Accepted,
) -> Result<(u128, RenderStats, Accepted)> {
    let deadline = Instant::now() + WAIT;
    player.engine.request_frame();
    loop {
        remaining(deadline, "measured frame")?;
        let start = Instant::now();
        if let FrameOutcome::Rendered(render) =
            player.engine.render_frame(player.started.elapsed())?
        {
            let wall = start.elapsed().as_nanos();
            let frame = accepted(&player.engine, options)?;
            if initial.plan.zip(frame.plan).is_some_and(|(a, b)| {
                a.cut_epoch != b.cut_epoch
                    || a.view_projection != b.view_projection
                    || a.output != b.output
                    || a.samples != b.samples
                    || a.scene_revision != b.scene_revision
            }) || initial
                .visibility
                .zip(frame.visibility)
                .is_some_and(|(a, b)| {
                    (a.effective, a.input, a.pages, a.slots, a.draws)
                        != (b.effective, b.input, b.pages, b.slots, b.draws)
                })
            {
                return Err(
                    "accepted view, cut or commands changed during the fixed workload".into(),
                );
            }
            return Ok((wall, render, frame));
        }
        wait_until(&player.engine, deadline, "measured frame")?;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepted_requirements_reject_silent_color_and_draw_fallback() {
        let options = Options::parse(
            "shared.pack".into(),
            [
                "--mode",
                "visibility",
                "--require-effective",
                "visibility",
                "--require-input",
                "indirect",
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .unwrap();
        assert!(matches_requirements(
            &options,
            VisibilityMode::Visibility,
            ClusterMode::Indirect,
            Some(VisibilityReason::None)
        ));
        assert!(!matches_requirements(
            &options,
            VisibilityMode::Forward,
            ClusterMode::Indirect,
            Some(VisibilityReason::Clipping)
        ));
        assert!(!matches_requirements(
            &options,
            VisibilityMode::Visibility,
            ClusterMode::Direct,
            Some(VisibilityReason::None)
        ));
    }

    #[test]
    fn expected_fallback_requires_the_accepted_reason() {
        let options = Options::parse(
            "shared.pack".into(),
            [
                "--mode",
                "visibility",
                "--require-effective",
                "forward",
                "--expect-fallback",
                "clipping",
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .unwrap();
        assert!(matches_requirements(
            &options,
            VisibilityMode::Forward,
            ClusterMode::Direct,
            Some(VisibilityReason::Clipping)
        ));
        assert!(!matches_requirements(
            &options,
            VisibilityMode::Forward,
            ClusterMode::Direct,
            Some(VisibilityReason::UnsupportedFrame)
        ));
        assert!(!matches_requirements(
            &options,
            VisibilityMode::Forward,
            ClusterMode::Direct,
            None
        ));
    }
}
