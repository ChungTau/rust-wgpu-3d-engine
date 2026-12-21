#![cfg(test)]

use super::*;

#[test]
fn minified_cooked_paths_use_same_authored_mip_chain_and_exact_id_map() {
    let Some(mut scene) = Scene::new() else {
        return;
    };
    let extent = (96, 72);
    // A 0.95 m panel covers 27.36 pixels. The mip-0 texture is 32 texels,
    // so the authored next mip contributes to the forward sampling oracle.
    let selected = scene.texture().unwrap();
    scene
        .engine
        .set_cluster_options(
            ClusterOptions::new(ClusterMode::Indirect)
                .with_limits(1, 1, 16 << 20)
                .unwrap(),
        )
        .unwrap();
    let forward = scene.engine.render_to_image(extent.0, extent.1).unwrap();
    assert_eq!(
        scene.engine.visibility_stats().unwrap().effective,
        VisibilityMode::Forward
    );
    scene
        .engine
        .set_cluster_options(ClusterOptions::new(ClusterMode::Direct))
        .unwrap();
    scene.engine.renderer_mut().request_visibility_capture();
    let color = scene.engine.render_to_image(extent.0, extent.1).unwrap();
    let stats = scene.engine.visibility_stats().unwrap();
    assert_eq!(stats.effective, VisibilityMode::Visibility);
    assert_eq!(scene.texture().unwrap(), selected);
    let Raster { plan, ids, depth } = take(scene.engine.device());
    assert_eq!((plan.frame, plan.attempt), (stats.frame, stats.attempt));
    let expected = expected_ids(&scene.source, extent);
    assert_eq!(ids.iter().zip(&expected).position(|(a, b)| a != b), None);
    assert!(ids.iter().zip(depth).all(|(id, z)| if *id == [0, 0] {
        z == 1.0
    } else {
        (z - 2.9 / 9.9).abs() <= 1e-7
    }));
    let mut histogram = [0_usize; 256];
    for (actual, reference) in color.pixels.iter().zip(&forward.pixels) {
        histogram[actual.abs_diff(*reference) as usize] += 1;
    }
    assert_eq!(histogram[2..].iter().sum::<usize>(), 0);
    let changed_pixels = color
        .pixels
        .as_chunks::<4>()
        .0
        .iter()
        .zip(forward.pixels.as_chunks::<4>().0)
        .filter(|(a, b)| a != b)
        .count();
    println!(
        "visibility_minified extent={extent:?} cut={} source_base={} changed_pixels={changed_pixels} delta1_channels={}",
        plan.cut_epoch, selected.source_base, histogram[1]
    );
}

#[test]
fn refused_and_unaccepted_visibility_frames_transfer_no_mapping() {
    let Some(mut scene) = Scene::new() else {
        return;
    };
    let engine = &mut scene.engine;
    let active = engine.frame_plan().unwrap();
    let subs = engine.submissions();
    engine.renderer_mut().request_visibility_capture();
    engine.stream_host.as_mut().unwrap().begin_present();
    let rejected_color = engine.render_to_image(EXTENT.0, EXTENT.1).unwrap();
    assert_eq!(engine.submissions(), subs + 1);
    // Real GPU work completed, with presentation authorization still withheld.
    assert!(CAPTURE.with_borrow(Option::is_none));
    assert_eq!(engine.frame_plan().unwrap().frame, active.frame);
    engine
        .stream_host
        .as_mut()
        .unwrap()
        .finish_present(false, &mut engine.renderer, &engine.scene);
    assert!(CAPTURE.with_borrow(Option::is_none));
    assert_eq!(engine.frame_plan().unwrap().frame, active.frame);

    engine.renderer_mut().request_visibility_capture();
    engine.stream_host.as_mut().unwrap().begin_present();
    let accepted_color = engine.render_to_image(EXTENT.0, EXTENT.1).unwrap();
    assert!(CAPTURE.with_borrow(Option::is_none));
    engine
        .stream_host
        .as_mut()
        .unwrap()
        .finish_present(true, &mut engine.renderer, &engine.scene);
    assert_eq!(
        engine.visibility_stats().unwrap().effective,
        VisibilityMode::Visibility
    );
    let accepted = take(engine.device()).plan;
    assert_eq!(engine.frame_plan().unwrap().frame, accepted.frame);
    assert_eq!(accepted.reset, crate::visibility::HistoryReset::Dropped);
    assert!(accepted.frame.serial > active.frame.serial);
    assert!(accepted_color.pixels == rejected_color.pixels);

    engine
        .renderer_mut()
        .set_visibility_mode(VisibilityMode::Visibility, None)
        .unwrap();
    engine.renderer_mut().request_visibility_capture();
    let missing_caps = engine.render_to_image(EXTENT.0, EXTENT.1).unwrap();
    let fallback = engine.visibility_stats().unwrap();
    assert_eq!(
        (fallback.effective, fallback.reason),
        (VisibilityMode::Forward, VisibilityReason::UnsupportedDevice)
    );
    assert_eq!(
        (
            fallback.attachment_bytes,
            fallback.upload_bytes,
            fallback.readback_bytes
        ),
        (0, 0, 0)
    );
    assert!(
        engine
            .frame_plan()
            .unwrap()
            .product(FrameProductKind::Id)
            .is_none()
    );
    assert!(CAPTURE.with_borrow(Option::is_none));

    engine.restore_visibility_mode().unwrap();
    engine.renderer_mut().request_visibility_capture();
    let tiny_color = engine.render_to_image(1, 1).unwrap();
    let tiny = engine.visibility_stats().unwrap();
    assert_eq!(
        (tiny.effective, tiny.reason),
        (VisibilityMode::Forward, VisibilityReason::Degenerate)
    );
    assert_eq!(tiny.readback_bytes, 0);
    assert!(CAPTURE.with_borrow(Option::is_none));
    assert_eq!(tiny_color.pixels, missing_caps.pixels[..4]);

    // The reconstruction guard declines subpixel panels. A 1×1 pass can
    // still prove the cleared products when all triangles are trivially out.
    let first = scene.cooked.nodes()[0].handle();
    let second = scene.cooked.nodes()[1].handle();
    let outside = InstanceTransform::new(Mat4::from_translation(Vec3::X * 8.0));
    engine
        .scene_mut()
        .set_node_keyed_instances(first, vec![(4, outside), (9, outside)])
        .unwrap();
    engine
        .scene_mut()
        .set_node_keyed_instances(second, vec![(1, outside)])
        .unwrap();
    engine.renderer_mut().request_visibility_capture();
    let clear = engine.render_to_image(1, 1).unwrap();
    let tiny = engine.visibility_stats().unwrap();
    assert_eq!(
        (tiny.effective, tiny.reason),
        (VisibilityMode::Visibility, VisibilityReason::None)
    );
    let raster = take(engine.device());
    assert_eq!(
        (raster.plan.allocation, raster.plan.output),
        ([1, 1], [1, 1])
    );
    assert_eq!(raster.ids, [[0, 0]]);
    assert_eq!(raster.depth, [1.0]);
    assert_eq!(tiny.readback_bytes, 512);
    assert_eq!(clear.pixels, tiny_color.pixels);
    engine
        .scene_mut()
        .set_node_keyed_instances(
            first,
            vec![(4, InstanceTransform::new(Mat4::IDENTITY)), (9, outside)],
        )
        .unwrap();
    engine
        .scene_mut()
        .set_node_keyed_instances(second, vec![(1, InstanceTransform::new(Mat4::IDENTITY))])
        .unwrap();

    engine.set_visibility_mode(VisibilityMode::Forward).unwrap();
    let forward = engine.render_to_image(EXTENT.0, EXTENT.1).unwrap();
    assert!(forward.pixels == missing_caps.pixels);
    engine
        .set_visibility_mode(VisibilityMode::Visibility)
        .unwrap();
    engine.renderer_mut().request_visibility_capture();
    let no_proof = engine.render_to_image(EXTENT.0, EXTENT.1).unwrap();
    let fallback = engine.visibility_stats().unwrap();
    assert_eq!(
        (fallback.effective, fallback.reason),
        (VisibilityMode::Forward, VisibilityReason::MissingProof)
    );
    assert_eq!(fallback.readback_bytes, 0);
    assert!(CAPTURE.with_borrow(Option::is_none));
    assert!(no_proof.pixels == forward.pixels);

    engine
        .set_visibility_mode(VisibilityMode::Disabled)
        .unwrap();
    let disabled = engine.render_to_image(EXTENT.0, EXTENT.1).unwrap();
    assert!(disabled.pixels == forward.pixels);
    assert!(engine.frame_plan().is_none());
    assert!(engine.visibility_stats().is_none());
    assert!(CAPTURE.with_borrow(Option::is_none));
    assert!(engine.take_errors().is_empty());
    println!(
        "visibility_refusals accepted={:?} {:?}; rejected_transfer=0 missing_caps=0 missing_proof=0 disabled=ordinary",
        accepted.frame, accepted.attempt
    );
}

#[test]
fn equal_depth_second_meshlet_exposes_both_primitives_with_perspective_and_tint() {
    let Some(mut scene) = Scene::with_repeated_meshlets(true) else {
        return;
    };
    let lens = Camera::perspective(1.1, 0.1, 10.0).looking_at(Vec3::Z * 1.85, Vec3::ZERO, Vec3::Y);
    let tilt = [
        Mat4::from_translation(Vec3::new(0.023, -0.019, 0.053))
            * Mat4::from_rotation_y(0.38)
            * Mat4::from_scale(Vec3::new(0.86, 1.11, 0.91)),
        Mat4::from_translation(Vec3::new(-0.008, -0.004, -0.031))
            * Mat4::from_rotation_x(-0.27)
            * Mat4::from_scale(Vec3::new(1.07, 0.86, 0.82)),
    ];
    let first = scene.cooked.nodes()[0].handle();
    let second = scene.cooked.nodes()[1].handle();
    let camera = scene.engine.scene_mut();
    camera.set_camera(lens);
    camera
        .set_node_keyed_instances(
            first,
            vec![
                (
                    4,
                    InstanceTransform::new(tilt[0]).with_tint(Color::rgb(0.83, 0.92, 0.58)),
                ),
                (
                    9,
                    InstanceTransform::new(Mat4::from_translation(Vec3::X * 8.0)),
                ),
            ],
        )
        .unwrap();
    camera
        .set_node_keyed_instances(
            second,
            vec![(
                1,
                InstanceTransform::new(tilt[1]).with_tint(Color::rgb(0.92, 0.51, 0.87)),
            )],
        )
        .unwrap();
    let (expected_ids, expected_depth) = source_raster(
        &scene.source,
        EXTENT,
        lens,
        [(tilt[0], [[2, 0], [2, 1]]), (tilt[1], [[6, 0], [6, 1]])],
    );
    let selected = scene.texture().unwrap();
    scene
        .engine
        .set_cluster_options(
            ClusterOptions::new(ClusterMode::Indirect)
                .with_limits(1, 1, 16 << 20)
                .unwrap(),
        )
        .unwrap();
    scene
        .engine
        .renderer_mut()
        .set_frame_diagnostics_enabled(true);
    let reference = scene.draw();
    let fallback = scene.engine.visibility_stats().unwrap();
    assert_eq!(fallback.effective, VisibilityMode::Forward);
    use crate::{FramePass, FrameResource};
    let diagnostics = scene.engine.renderer().frame_diagnostics().unwrap();
    assert_eq!(
        diagnostics.stream_frame,
        Some((fallback.frame, fallback.attempt))
    );
    assert_eq!(
        diagnostics.passes().last().unwrap().kind,
        FramePass::Forward
    );
    assert_eq!(diagnostics.work.dispatches, 0);

    scene
        .engine
        .set_cluster_options(ClusterOptions::new(ClusterMode::Indirect))
        .unwrap();
    scene.engine.renderer_mut().request_cluster_arguments();
    scene.engine.renderer_mut().request_visibility_capture();
    let actual = scene.draw();
    let stats = scene.engine.visibility_stats().unwrap();
    assert_eq!(
        (stats.effective, stats.input, stats.pages, stats.slots),
        (VisibilityMode::Visibility, ClusterMode::Indirect, 1, 6)
    );
    let diagnostics = scene.engine.renderer().frame_diagnostics().unwrap();
    assert_eq!(diagnostics.stream_frame, Some((stats.frame, stats.attempt)));
    assert_eq!(diagnostics.work.dispatches, 1);
    assert_eq!(
        diagnostics
            .passes()
            .iter()
            .map(|pass| pass.kind)
            .collect::<Vec<_>>(),
        [
            FramePass::ClusterCull,
            FramePass::ClusterReadback,
            FramePass::VisibilityIdentify,
            FramePass::VisibilityResolve,
            FramePass::VisibilityReadback,
        ],
    );
    assert_eq!(diagnostics.passes()[2].work.draws, stats.draws);
    assert!(
        diagnostics.passes()[2]
            .reads
            .contains(FrameResource::ClusterCulling)
    );
    assert!(
        diagnostics.passes()[3]
            .reads
            .contains(FrameResource::VisibilityId)
    );
    assert_eq!(diagnostics.passes()[4].count, 2);
    let Raster { plan, ids, depth } = take(scene.engine.device());
    let (stamp, words, cpu) = take_test_arguments(scene.engine.device());
    assert_eq!((stamp.frame, stamp.attempt), (plan.frame, plan.attempt));
    assert_eq!(
        words,
        [
            [378, 1, 0, 0, 0],
            [6, 1, 378, 0, 0],
            [378, 0, 0, 0, 0],
            [6, 0, 378, 0, 0],
            [378, 1, 0, 0, 0],
            [6, 1, 378, 0, 0],
        ]
    );
    assert_eq!(words, cpu);
    if let Some(path) = std::env::var_os("W3D_R10_E_DESKTOP_DUMP") {
        let out = std::path::PathBuf::from(path);
        std::fs::write(out.join("forward.rgba"), &reference.pixels).unwrap();
        std::fs::write(out.join("visibility.rgba"), &actual.pixels).unwrap();
        let words = ids
            .iter()
            .flat_map(|pair| pair.iter().flat_map(|word| word.to_le_bytes()))
            .collect::<Vec<_>>();
        std::fs::write(out.join("visibility.id-rg32le"), words).unwrap();
        let depths = depth
            .iter()
            .flat_map(|depth| depth.to_le_bytes())
            .collect::<Vec<_>>();
        std::fs::write(out.join("visibility.depth-f32le"), depths).unwrap();
    }
    let mismatches: Vec<_> = ids
        .iter()
        .zip(&expected_ids)
        .enumerate()
        .filter(|&(_, (a, b))| a != b)
        .collect();
    assert!(
        mismatches.is_empty(),
        "{} ID mismatches, first {:?}",
        mismatches.len(),
        &mismatches[..mismatches.len().min(8)]
    );
    for id in [[2, 0], [2, 1], [6, 0], [6, 1]] {
        assert!(ids.contains(&id));
    }
    assert_eq!(scene.texture().unwrap(), selected);
    let mut max_depth_error = 0.0_f64;
    let mut depth_ulps = 0;
    let mut min = 1.0_f32;
    let mut max = 0.0_f32;
    for ((id, &got), expected) in ids.iter().zip(&depth).zip(expected_depth) {
        assert!(got.is_finite());
        if *id == [0, 0] {
            assert_eq!(got, 1.0);
        } else {
            max_depth_error = max_depth_error.max((f64::from(got) - expected).abs());
            depth_ulps = depth_ulps.max(got.to_bits().abs_diff((expected as f32).to_bits()));
            min = min.min(got);
            max = max.max(got);
        }
    }
    assert!(
        max - min > 0.005,
        "perspective depth must vary across the two tilted panels"
    );
    // Compare the analytic depth to the backend's float raster interpolation,
    // then require the actual direct and indirect depth buffers to be exact.
    assert!(
        depth_ulps <= 4,
        "depth error {max_depth_error} ({depth_ulps} ULP)"
    );
    scene
        .engine
        .set_cluster_options(ClusterOptions::new(ClusterMode::Direct))
        .unwrap();
    scene.engine.renderer_mut().request_visibility_capture();
    let direct_color = scene.draw();
    let direct = take(scene.engine.device());
    assert_eq!(
        scene.engine.visibility_stats().unwrap().input,
        ClusterMode::Direct
    );
    assert_eq!(direct.plan.cut_epoch, plan.cut_epoch);
    assert_eq!(direct.ids.iter().zip(&ids).position(|(a, b)| a != b), None);
    assert_eq!(
        direct
            .depth
            .iter()
            .zip(&depth)
            .position(|(a, b)| a.to_bits() != b.to_bits()),
        None
    );
    assert_eq!(
        direct_color
            .pixels
            .iter()
            .zip(&actual.pixels)
            .position(|(a, b)| a != b),
        None
    );
    let max_color_error = actual
        .pixels
        .iter()
        .zip(&reference.pixels)
        .map(|(actual, expected)| actual.abs_diff(*expected))
        .max()
        .unwrap();
    println!(
        "visibility_perspective frame={:?} args={words:?} foreground_depth={min}..{max} max_depth_error={max_depth_error} depth_ulps={depth_ulps} max_color_error={max_color_error}",
        plan.frame
    );
    assert!(max_color_error <= 1);
}
