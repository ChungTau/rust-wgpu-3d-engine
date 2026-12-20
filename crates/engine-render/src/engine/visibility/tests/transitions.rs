#![cfg(test)]

use std::io;
use std::sync::{Condvar, Mutex};

use super::*;
use crate::streaming::manifest::AssetManifest;
use crate::streaming::{MemorySource, Pack, SourceId};
use crate::visibility::HistoryReset;

#[derive(Default)]
struct ReadState {
    entered: bool,
    released: bool,
    completed: usize,
}

#[derive(Default)]
struct ReadGate {
    state: Mutex<ReadState>,
    changed: Condvar,
}

impl ReadGate {
    fn release(&self) {
        self.state.lock().unwrap().released = true;
        self.changed.notify_all();
    }
}

struct ReleaseOnDrop(Arc<ReadGate>);

impl Drop for ReleaseOnDrop {
    fn drop(&mut self) {
        self.0.release();
    }
}

struct GatedPage {
    source: MemorySource,
    span: (u64, u64),
    gate: Arc<ReadGate>,
}

impl Source for GatedPage {
    fn id(&self) -> SourceId {
        self.source.id()
    }

    fn len(&self) -> u64 {
        self.source.len()
    }

    fn external_bytes(&self) -> u64 {
        self.source.external_bytes()
    }

    fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> io::Result<()> {
        if (offset, dst.len() as u64) == self.span {
            let mut state = self.gate.state.lock().unwrap();
            state.entered = true;
            let (state, _) = self
                .gate
                .changed
                .wait_timeout_while(state, WAIT, |state| !state.released)
                .unwrap();
            if !state.released {
                return Err(io::ErrorKind::TimedOut.into());
            }
            drop(state);
            self.source.read_exact_at(offset, dst)?;
            self.gate.state.lock().unwrap().completed += 1;
            return Ok(());
        }
        self.source.read_exact_at(offset, dst)
    }
}

fn use_forward(scene: &mut Scene) {
    // The small R9 cap retains the physical proof and picks existing forward
    // rendering without changing the visibility mode or clearing proof.
    scene
        .engine
        .set_cluster_options(
            ClusterOptions::new(ClusterMode::Indirect)
                .with_limits(1, 1, 16 << 20)
                .unwrap(),
        )
        .unwrap();
}

fn use_visibility(scene: &mut Scene) {
    scene
        .engine
        .set_cluster_options(ClusterOptions::new(ClusterMode::Direct))
        .unwrap();
}

fn mapped_draw(scene: &mut Scene) -> (ImageData, Raster) {
    scene.engine.renderer_mut().request_visibility_capture();
    let image = scene.draw();
    let stats = scene.engine.visibility_stats().unwrap();
    assert_eq!(
        (stats.effective, stats.reason),
        (VisibilityMode::Visibility, VisibilityReason::None)
    );
    let raster = take(scene.engine.device());
    assert_eq!(
        (raster.plan.frame, raster.plan.attempt),
        (stats.frame, stats.attempt)
    );
    (image, raster)
}

fn color_error(visibility: &ImageData, forward: &ImageData) -> (usize, u8) {
    let mut pixels = 0;
    let mut max = 0;
    for (a, b) in visibility
        .pixels
        .as_chunks::<4>()
        .0
        .iter()
        .zip(forward.pixels.as_chunks::<4>().0)
    {
        pixels += usize::from(a != b);
        for (x, y) in a.iter().zip(b) {
            max = max.max(x.abs_diff(*y));
        }
    }
    (pixels, max)
}

#[test]
fn active_r7_mip_transition_resets_history_and_keeps_exact_accepted_raster() {
    let (memory, key, source, texels) = shared_visibility_fixture(false);
    let pack = Pack::open(Arc::new(memory.clone()), PackLimits::default()).unwrap();
    let manifest = AssetManifest::read(&pack, key, Default::default()).unwrap();
    let mip_zero = pack
        .entry(manifest.textures[0].fallback.key.mip_key(0))
        .unwrap();
    let gated_span = (mip_zero.offset, mip_zero.stored);
    assert_eq!(gated_span.1, 4096);
    let gate = Arc::new(ReadGate::default());
    let source_pages = Arc::new(GatedPage {
        source: memory,
        span: gated_span,
        gate: gate.clone(),
    });
    let _release_on_exit = ReleaseOnDrop(gate.clone());
    let Some(mut scene) = Scene::install(source_pages, key, source, texels, camera(12.0)) else {
        return;
    };
    let deadline = Instant::now() + WAIT;
    loop {
        scene.draw();
        let geometry = scene
            .engine
            .geometry_info(scene.cooked.meshes()[0])
            .unwrap();
        if geometry.active_pages == 2
            && scene
                .texture()
                .is_some_and(|image| image.visible_use && image.source_base == 1)
        {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "coarse streamed mip not active: {:?}",
            scene.texture()
        );
        std::thread::park_timeout(Duration::from_millis(1));
    }

    // Hold the source's exact top mip while warming the near projection. Both
    // color paths must consume the same visible coarse view during this gate.
    scene.engine.scene_mut().set_camera(camera(CAMERA_HEIGHT));
    use_forward(&mut scene);
    let coarse_forward = scene.draw();
    let coarse_mip = scene.texture().unwrap();
    assert!(coarse_mip.visible_use && coarse_mip.source_base == 1);
    assert_eq!(
        scene.engine.visibility_stats().unwrap().effective,
        VisibilityMode::Forward
    );
    use_visibility(&mut scene);
    let (coarse_color, _) = mapped_draw(&mut scene);
    let (_, coarse) = mapped_draw(&mut scene);
    assert_eq!(scene.texture().unwrap(), coarse_mip);
    assert_eq!(coarse.plan.reset, HistoryReset::None);
    let coarse_diff = color_error(&coarse_color, &coarse_forward);
    assert!(
        coarse_diff.1 <= 1,
        "coarse textured PBR comparison: {coarse_diff:?}"
    );
    let before_release = Instant::now() + WAIT;
    while !gate.state.lock().unwrap().entered {
        scene.draw();
        assert!(
            Instant::now() < before_release,
            "the real R7 worker never requested mip zero"
        );
        std::thread::park_timeout(Duration::from_millis(1));
    }
    assert_eq!(gate.state.lock().unwrap().completed, 0);
    gate.release();

    // A settled camera isolates the history discontinuity due to the texture
    // publication. Examine every eligible accepted frame until the new view.
    let deadline = Instant::now() + WAIT;
    let (fine_color, fine, fine_mip) = loop {
        let (image, raster) = mapped_draw(&mut scene);
        let selected = scene.texture().unwrap();
        println!(
            "r7_transition_observed frame={:?} reset={:?} previous={} mip={} visible={} alloc={:?} vs_coarse={:?}",
            raster.plan.frame,
            raster.plan.reset,
            raster.plan.previous_view_projection.is_some(),
            selected.source_base,
            selected.visible_use,
            selected.allocation,
            color_error(&image, &coarse_color)
        );
        if selected.source_base == 0 && selected.visible_use {
            break (image, raster, selected);
        }
        assert_eq!(selected, coarse_mip);
        assert!(
            Instant::now() < deadline,
            "new mip never reached accepted main color"
        );
        std::thread::park_timeout(Duration::from_millis(1));
    };
    assert_eq!(gate.state.lock().unwrap().completed, 1);
    assert_eq!(coarse_mip.variant, fine_mip.variant);
    assert_eq!(coarse_mip.encoding, fine_mip.encoding);
    assert_ne!(coarse_mip.allocation, fine_mip.allocation);
    assert!(coarse_mip.view_epoch < fine_mip.view_epoch);
    assert_ne!(coarse.plan.frame, fine.plan.frame);
    assert_ne!(
        coarse
            .plan
            .product(FrameProductKind::Id)
            .unwrap()
            .allocation,
        fine.plan.product(FrameProductKind::Id).unwrap().allocation
    );
    assert_eq!(coarse.plan.cut_epoch, fine.plan.cut_epoch);
    assert_eq!(coarse.plan.view_projection, fine.plan.view_projection);
    assert!(coarse.ids == fine.ids);
    assert!(coarse.depth == fine.depth);
    assert!(coarse_color.pixels != fine_color.pixels);
    let (settled_color, settled) = mapped_draw(&mut scene);
    assert_eq!(scene.texture().unwrap(), fine_mip);
    assert_eq!(settled.plan.cut_epoch, fine.plan.cut_epoch);
    assert!(settled_color.pixels == fine_color.pixels);
    assert!(settled.ids == fine.ids);
    assert!(settled.depth == fine.depth);

    use_forward(&mut scene);
    let fine_forward = scene.draw();
    assert_eq!(scene.texture().unwrap(), fine_mip);
    assert_eq!(
        scene.engine.frame_plan().unwrap().cut_epoch,
        fine.plan.cut_epoch
    );
    let fine_diff = color_error(&fine_color, &fine_forward);
    println!(
        "r7_transition_first_new_vs_forward={fine_diff:?} next_stable_reset={:?}",
        settled.plan.reset
    );
    assert_eq!(fine.plan.reset, HistoryReset::Scene);
    assert_eq!(fine.plan.previous_view_projection, None);
    assert_eq!(settled.plan.reset, HistoryReset::None);
    assert_eq!(
        settled.plan.previous_view_projection,
        Some(fine.plan.view_projection)
    );
    assert!(fine_diff.1 <= 1);
    assert!(scene.engine.take_errors().is_empty());
    println!(
        "r7_transition span={gated_span:?} reads={} frame={:?}->{:?} mip={}->{} view={}->{} alloc={:?}->{:?} cut={} history={:?} coarse_forward_diff={coarse_diff:?} fine_forward_diff={fine_diff:?}",
        gate.state.lock().unwrap().completed,
        coarse.plan.frame,
        fine.plan.frame,
        coarse_mip.source_base,
        fine_mip.source_base,
        coarse_mip.view_epoch,
        fine_mip.view_epoch,
        coarse_mip.allocation,
        fine_mip.allocation,
        fine.plan.cut_epoch,
        fine.plan.reset
    );
}

#[test]
fn active_r8_cut_transition_draws_only_complete_accepted_cut_and_restarts_history() {
    let ((memory, key, model, texels), gated_span) =
        crate::engine::cluster::causality::authored_visibility_fixture();
    let gate = Arc::new(ReadGate::default());
    let source_pages = Arc::new(GatedPage {
        source: memory,
        span: gated_span,
        gate: gate.clone(),
    });
    let _release_on_exit = ReleaseOnDrop(gate.clone());
    let Some(mut scene) = Scene::install(source_pages, key, model, texels, camera(CAMERA_HEIGHT))
    else {
        return;
    };
    scene.engine.scene_mut().set_lod_bias(0.002);
    let mesh = scene.cooked.meshes()[0];
    let deadline = Instant::now() + WAIT;
    while !(scene
        .engine
        .geometry_info(mesh)
        .is_some_and(|g| g.triangles == 1)
        && scene
            .texture()
            .is_some_and(|image| image.source_base == 0 && image.visible_use))
    {
        scene.draw();
        assert!(
            Instant::now() < deadline,
            "coarse cut did not publish {:?}",
            scene.engine.geometry_info(mesh)
        );
        std::thread::park_timeout(Duration::from_millis(1));
    }

    let shared_mip = scene.texture().unwrap();
    scene.engine.scene_mut().set_lod_bias(8.0);
    let deadline = Instant::now() + WAIT;
    while !gate.state.lock().unwrap().entered {
        scene.draw();
        assert!(
            Instant::now() < deadline,
            "real R8 worker did not request the gated child payload"
        );
        std::thread::park_timeout(Duration::from_millis(1));
    }
    let before = scene.engine.geometry_info(mesh).unwrap();
    assert_eq!((before.triangles, before.active_pages), (1, 1));
    assert_eq!(gate.state.lock().unwrap().completed, 0);
    use_forward(&mut scene);
    let coarse_forward = scene.draw();
    assert_eq!(
        scene.engine.frame_plan().unwrap().cut_epoch,
        before.cut_epoch
    );
    use_visibility(&mut scene);
    let (coarse_color, _) = mapped_draw(&mut scene);
    let (_, coarse) = mapped_draw(&mut scene);
    assert_eq!(coarse.plan.reset, HistoryReset::None);
    assert_eq!(coarse.plan.cut_epoch, before.cut_epoch);
    assert_eq!(scene.texture().unwrap(), shared_mip);
    let coarse_diff = color_error(&coarse_color, &coarse_forward);
    assert!(coarse_diff.1 <= 1);
    gate.release();

    let deadline = Instant::now() + WAIT;
    let (fine_color, fine, after) = loop {
        let (image, raster) = mapped_draw(&mut scene);
        let geometry = scene.engine.geometry_info(mesh).unwrap();
        println!(
            "r8_transition_observed frame={:?} reset={:?} current_cut={} active_cut={} triangles={} vs_coarse={:?}",
            raster.plan.frame,
            raster.plan.reset,
            raster.plan.cut_epoch,
            geometry.cut_epoch,
            geometry.triangles,
            color_error(&image, &coarse_color)
        );
        if raster.plan.cut_epoch != before.cut_epoch {
            assert_eq!(raster.plan.cut_epoch, geometry.cut_epoch);
            break (image, raster, geometry);
        }
        assert!(raster.ids == coarse.ids && raster.depth == coarse.depth);
        assert!(image.pixels == coarse_color.pixels);
        assert!(
            Instant::now() < deadline,
            "fine cut never reached accepted frame"
        );
        std::thread::park_timeout(Duration::from_millis(1));
    };
    assert_eq!(gate.state.lock().unwrap().completed, 1);
    assert!(after.cut_epoch > before.cut_epoch);
    assert_eq!(after.triangles, 3);
    assert!(after.active_pages >= 2);
    assert_eq!(coarse.plan.view_projection, fine.plan.view_projection);
    assert_eq!(fine.plan.reset, HistoryReset::Scene);
    assert_eq!(fine.plan.previous_view_projection, None);
    assert_ne!(
        coarse
            .plan
            .product(FrameProductKind::Id)
            .unwrap()
            .allocation,
        fine.plan.product(FrameProductKind::Id).unwrap().allocation
    );
    assert!(coarse.ids != fine.ids && coarse.depth != fine.depth);
    assert!(coarse_color.pixels != fine_color.pixels);

    use_forward(&mut scene);
    let fine_forward = scene.draw();
    let matched = scene.engine.geometry_info(mesh).unwrap();
    assert_eq!(scene.texture().unwrap(), shared_mip);
    assert_eq!(
        (matched.cut_epoch, matched.triangles, matched.active_pages),
        (after.cut_epoch, after.triangles, after.active_pages)
    );
    assert_eq!(
        scene.engine.frame_plan().unwrap().cut_epoch,
        fine.plan.cut_epoch
    );
    let fine_diff = color_error(&fine_color, &fine_forward);
    assert!(fine_diff.1 <= 1);
    assert!(scene.engine.take_errors().is_empty());
    println!(
        "r8_transition span={gated_span:?} old_cut={} new_cut={} pages={}->{} history={:?} coarse_forward_diff={coarse_diff:?} fine_forward_diff={fine_diff:?}",
        before.cut_epoch, after.cut_epoch, before.active_pages, after.active_pages, fine.plan.reset
    );
}
