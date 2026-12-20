#![cfg(test)]

use super::*;

#[test]
fn suppression_uses_only_a_contributing_install_and_keeps_its_roots_charged() {
    let Some(mut rig) = Rig::new(packed(&roots(2), None), 4096, 16) else {
        return;
    };
    rig.bind().unwrap();
    let asset = rig.scene.cooked_install(&rig.instance).unwrap().clone();
    let second = rig.scene.add_cooked(&asset).unwrap();
    rig.geometry
        .bind(&rig.session, &rig.scene, &second)
        .unwrap();
    for _ in 0..4 {
        rig.upload();
    }
    let first = rig.mesh(0);
    let second = rig.scene.resolve(second.meshes()[0]).unwrap();
    let full = rig.geometry.cut_snapshot();
    let epoch = full.epoch();
    let gpu = rig.device.used().gpu;
    let requested = rig.geometry.stats().requested_pages;
    assert_eq!(full.draw_page_count(), 4);
    assert!(
        rig.geometry
            .limit_receipt(
                &rig.session,
                epoch,
                [second, first].into_iter(),
                ReceiptFallback::Suppress
            )
            .unwrap()
    );
    assert_eq!(rig.geometry.cut().draw_page_count(), 2);
    assert!(rig.geometry.cut().pages(first).is_some());
    assert!(rig.geometry.cut().pages(second).is_none());
    assert!(full.pages(second).is_some());
    assert_eq!(rig.geometry.info(first).unwrap().fallback, None);
    let limited = rig.geometry.info(second).unwrap();
    assert_eq!(limited.state, GeometryState::Limited);
    assert_eq!(limited.fallback, Some(GeometryFailure::ReceiptCapacity));
    assert_eq!(limited.active_pages, 0);
    assert_eq!(limited.resident_pages, 1);
    assert_eq!(rig.geometry.stats().limited_groups, 1);
    assert_eq!(rig.geometry.stats().failed_groups, 0);
    assert_eq!(rig.device.used().gpu, gpu);
    assert!(
        !rig.geometry
            .limit_receipt(
                &rig.session,
                epoch,
                [first].into_iter(),
                ReceiptFallback::Suppress
            )
            .unwrap()
    );
    assert!(rig.geometry.reset_receipt_limits(&rig.session).unwrap());
    assert!(!rig.geometry.reset_receipt_limits(&rig.session).unwrap());
    assert_eq!(rig.geometry.cut().draw_page_count(), 4);
    assert_eq!(rig.geometry.stats().limited_groups, 0);
    assert_eq!(rig.geometry.stats().requested_pages, requested);
    assert_eq!(rig.device.used().gpu, gpu);
    rig.prior_wakes();
    rig.quiet();
}

#[test]
fn structural_write_limit_is_diagnostic_only_for_unmet_demand_and_retains_ready_payloads() {
    let Some(mut rig) = Rig::new(packed(&compile(), None), 4096, 4) else {
        return;
    };
    rig.bind().unwrap();
    rig.upload();
    let mesh = rig.mesh(0);
    let coarse = rig.geometry.cut_snapshot();
    let base = coarse.pages(mesh).unwrap()[0].candidate.lease().id();
    rig.geometry.set_receipt_available(false);
    assert_eq!(rig.info().fallback, None);
    assert_eq!(rig.geometry.stats().limited_groups, 0);
    rig.draw(true, true);
    let revision = rig.geometry.info_revision();
    rig.observe(1, true, 1, 1.0);
    assert!(rig.geometry.info_revision() > revision);
    assert_eq!(rig.info().fallback, Some(GeometryFailure::ReceiptCapacity));
    assert_eq!(rig.geometry.stats().limited_groups, 1);
    assert_eq!(rig.geometry.stats().requested_pages, 1);
    assert_eq!(rig.geometry.cut().epoch(), coarse.epoch());
    rig.prior_wakes();
    rig.quiet();

    let revision = rig.geometry.info_revision();
    rig.geometry.set_receipt_available(true);
    assert!(rig.geometry.info_revision() > revision);
    rig.until(|rig| rig.geometry.ready().count() == 2);
    let held = rig.geometry.retained.used().cpu;
    rig.geometry.set_receipt_available(false);
    assert_eq!(rig.geometry.retained.used().cpu, held);
    assert_eq!(rig.geometry.window_depth(), 2);
    assert_eq!(rig.geometry.stats().canceled_pages, 0);
    assert_eq!(rig.geometry.stats().requested_pages, 3);
    assert_eq!(rig.info().fallback, Some(GeometryFailure::ReceiptCapacity));
    rig.prior_wakes();
    rig.quiet_with_ready(2);

    rig.geometry.set_receipt_available(true);
    assert_eq!(
        rig.geometry.cut().pages(mesh).unwrap()[0]
            .candidate
            .lease()
            .id(),
        base
    );
    // An admitted proposal already has a write and is not a blocked missing page.
    let first = rig.next_upload();
    let second = rig.next_upload();
    rig.geometry.set_receipt_available(false);
    assert_eq!(rig.info().fallback, None);
    assert_eq!(rig.geometry.stats().limited_groups, 0);
    rig.submit(first, true);
    assert_eq!(rig.info().active_pages, 1);
    rig.submit(second, true);
    assert_eq!(rig.info().active_pages, 2);
    assert_eq!(rig.info().fallback, None);
    assert_eq!(rig.geometry.stats().requested_pages, 3);
    rig.prior_wakes();
    rig.quiet();
}

#[test]
fn failed_cut_rebuild_leaves_limit_and_draw_snapshot_unchanged() {
    let Some(mut rig) = Rig::new(packed(&roots(2), None), 4096, 16) else {
        return;
    };
    rig.bind().unwrap();
    rig.upload();
    rig.upload();
    let mesh = rig.mesh(0);
    let same_cut = rig.geometry.cut_snapshot();
    let ledger = rig.geometry.retained.clone();
    let hold = ledger
        .reserve(pages::cpu(ledger.cap().cpu - ledger.used().cpu))
        .unwrap();
    assert!(
        rig.geometry
            .limit_receipt(
                &rig.session,
                same_cut.epoch(),
                [mesh].into_iter(),
                ReceiptFallback::Suppress
            )
            .is_err()
    );
    assert!(Arc::ptr_eq(&rig.geometry.cut_snapshot(), &same_cut));
    assert_eq!(rig.info().fallback, None);
    assert!(rig.geometry.installs.iter().all(|install| {
        !install.pending_suppression
            && install
                .meshes
                .iter()
                .flatten()
                .all(|mesh| !mesh.pending_roots_only)
    }));
    drop(hold);
    assert!(
        rig.geometry
            .limit_receipt(
                &rig.session,
                same_cut.epoch(),
                [mesh].into_iter(),
                ReceiptFallback::Suppress
            )
            .unwrap()
    );
    let suppressed = rig.geometry.cut_snapshot();
    let hold = ledger
        .reserve(pages::cpu(ledger.cap().cpu - ledger.used().cpu))
        .unwrap();
    assert!(rig.geometry.reset_receipt_limits(&rig.session).is_err());
    assert!(Arc::ptr_eq(&rig.geometry.cut_snapshot(), &suppressed));
    assert_eq!(rig.info().fallback, Some(GeometryFailure::ReceiptCapacity));
    drop(hold);
    assert!(rig.geometry.reset_receipt_limits(&rig.session).unwrap());
    assert!(rig.geometry.cut().pages(mesh).is_some());
}

#[test]
fn dynamic_root_failure_counts_once_for_a_multi_mesh_installation() {
    let Some(mut rig) = Rig::new(packed(&roots(2), None), 768, 32) else {
        return;
    };
    rig.bind().unwrap();
    let competing = Cost {
        gpu: 640,
        slots: 1,
        ..Cost::default()
    };
    rig.geometry
        .set_shared_obligations((competing, competing), Cost::default());
    rig.until(|rig| rig.info().fallback == Some(GeometryFailure::GroupBudget));
    for mesh in 0..2 {
        assert_eq!(
            rig.geometry.info(rig.mesh(mesh)).unwrap().fallback,
            Some(GeometryFailure::GroupBudget)
        );
    }
    assert_eq!(rig.geometry.stats().limited_groups, 1);
    assert_eq!(rig.geometry.stats().failed_groups, 0);
    assert_eq!(rig.geometry.stats().requested_pages, 0);
    rig.prior_wakes();
    rig.quiet();
}

fn authored_pair() -> CompiledGeometry {
    use super::super::super::{AuthoredLevel, MeshSplits};
    use engine_core::mesh::StandardVertex;
    use engine_core::{Indices, MeshData};

    let make_model = |split| {
        let mut points = vec![[0.0f32, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]];
        if split {
            points.push([0.5, 0.5, 0.25]);
        }
        let indices = if split {
            vec![0, 1, 3, 1, 2, 3, 2, 0, 3]
        } else {
            vec![0, 1, 2]
        };
        ModelData {
            primitives: (0..2)
                .map(|_| ModelPrimitive {
                    mesh: Arc::new(
                        MeshData::from_standard_vertices(
                            points
                                .iter()
                                .map(|&p| {
                                    StandardVertex::new(p, [0.0, 0.0, 1.0], [p[0], p[1]], [1.0; 4])
                                })
                                .collect(),
                            Some(Indices::U32(indices.clone())),
                        )
                        .unwrap(),
                    ),
                    material: None,
                    transform: Mat4::IDENTITY,
                    name: None,
                })
                .collect(),
            ..ModelData::default()
        }
    };
    let coarse = make_model(false);
    let fine = make_model(true);
    let splits = (0..2)
        .map(|mesh| MeshSplits {
            mesh,
            children: vec![vec![0, 1, 2]],
        })
        .collect::<Vec<_>>();
    GeometryCompiler::compile(
        ASSET,
        &fine,
        &[AuthoredLevel {
            model: &coarse,
            splits: &splits,
        }],
        GeometryLimits::default(),
    )
    .unwrap()
}

#[test]
fn coarsening_one_mesh_keeps_other_mesh_and_carried_detail_eligible() {
    let Some(mut rig) = Rig::new(packed(&authored_pair(), None), 4096, 32) else {
        return;
    };
    rig.bind().unwrap();
    rig.upload();
    rig.upload();
    let meshes = [rig.mesh(0), rig.mesh(1)];
    let roots = rig.geometry.cut_snapshot();
    let mut draw = rig.session.begin_frame(GENERATION).unwrap();
    let pass = draw
        .add_pass(Phase::Draw, ExecutionLane::WGPU, &[])
        .unwrap();
    for mesh in meshes {
        let page = &roots.pages(mesh).unwrap()[0];
        let last = page.meshlets.last().unwrap();
        draw.record_geometry(
            pass,
            &page.candidate,
            0..last.first_vertex + last.vertex_count,
            0..last.first_index + last.index_count,
            true,
        )
        .unwrap();
    }
    draw.record_geometry_cut(roots.epoch()).unwrap();
    rig.submit(draw, true);
    rig.geometry.policy.max_view_samples = 8;
    rig.geometry.begin_view(9, true).unwrap();
    for (ordinal, mesh) in meshes.into_iter().enumerate() {
        let node = rig.scene.resolve(rig.instance.nodes()[ordinal]).unwrap();
        assert!(rig.geometry.observe(GeometrySample {
            view: 9,
            mesh,
            node,
            instance: 0,
            placement: None,
            population_revision: None,
            model: Mat4::IDENTITY,
            view_matrix: Mat4::IDENTITY,
            projection: Mat4::IDENTITY,
            extent: [640, 480],
            perspective: false,
            near: 0.1,
            bias: 1.0,
            color: true,
        }));
    }
    rig.geometry.finish_view(&rig.session, 9, true);
    rig.until(|rig| rig.geometry.ready().count() == 4);
    rig.geometry.set_receipt_available(false);
    assert_eq!(rig.geometry.stats().limited_groups, 2);
    for mesh in meshes {
        assert_eq!(
            rig.geometry.info(mesh).unwrap().fallback,
            Some(GeometryFailure::ReceiptCapacity)
        );
    }
    rig.geometry.set_receipt_available(true);
    let intent = rig
        .geometry
        .ready()
        .find(|intent| intent.target().slot == meshes[0].index())
        .unwrap()
        .clone();
    let carried = {
        let mut frame = rig.session.begin_frame(GENERATION).unwrap();
        let upload = frame
            .add_pass(Phase::Upload, ExecutionLane::WGPU, &[])
            .unwrap();
        rig.stage_into(&mut frame, upload, intent.clone());
        frame
    };
    assert!(
        rig.geometry
            .limit_receipt(
                &rig.session,
                roots.epoch(),
                [meshes[0]].into_iter(),
                ReceiptFallback::RootsOnly
            )
            .unwrap()
    );
    assert!(intent.current());
    assert_eq!(rig.geometry.window_depth(), 3);
    assert_eq!(rig.geometry.ready().count(), 2);
    assert_eq!(rig.geometry.stats().limited_groups, 1);
    assert_eq!(rig.geometry.info(meshes[1]).unwrap().fallback, None);
    rig.submit(carried, true);
    rig.upload();
    rig.upload();
    assert_eq!(rig.geometry.cut().pages(meshes[0]).unwrap().len(), 1);
    assert_eq!(rig.geometry.cut().pages(meshes[1]).unwrap().len(), 2);
    assert_eq!(rig.geometry.info(meshes[0]).unwrap().resident_pages, 2);
    assert_eq!(rig.geometry.stats().canceled_pages, 0);
    assert!(rig.geometry.reset_receipt_limits(&rig.session).unwrap());
    assert_eq!(rig.geometry.ready().count(), 1);
    rig.upload();
    assert_eq!(rig.geometry.cut().draw_page_count(), 4);
    assert_eq!(rig.geometry.stats().requested_pages, 6);
    assert_eq!(rig.geometry.stats().limited_groups, 0);

    let both_fine = rig.geometry.cut_snapshot();
    assert!(
        rig.geometry
            .limit_receipt(
                &rig.session,
                both_fine.epoch(),
                [meshes[0]].into_iter(),
                ReceiptFallback::RootsOnly
            )
            .unwrap()
    );
    assert_eq!(rig.geometry.cut().pages(meshes[0]).unwrap().len(), 1);
    assert_eq!(rig.geometry.cut().pages(meshes[1]).unwrap().len(), 2);
    assert_eq!(rig.geometry.info(meshes[0]).unwrap().resident_pages, 3);
    assert_eq!(rig.geometry.root_page_count(meshes[0]), Some(1));
    assert!(rig.geometry.reset_receipt_limits(&rig.session).unwrap());
    assert_eq!(rig.geometry.cut().draw_page_count(), 4);
    assert_eq!(rig.geometry.stats().requested_pages, 6);
    rig.prior_wakes();
    rig.quiet();
}

#[test]
fn an_empty_suppressed_cut_stays_quiet_and_restores_the_same_root_allocations() {
    let Some(mut rig) = Rig::new(packed(&roots(2), None), 4096, 16) else {
        return;
    };
    rig.bind().unwrap();
    rig.upload();
    rig.upload();
    rig.draw(true, true);
    let meshes = [rig.mesh(0), rig.mesh(1)];
    let original = rig.geometry.cut_snapshot();
    let allocation = meshes.map(|mesh| original.pages(mesh).unwrap()[0].candidate.lease().id());
    let requested = rig.geometry.stats().requested_pages;
    let gpu = rig.device.used().gpu;
    assert!(!rig.geometry.needs_paint());
    assert!(
        rig.geometry
            .limit_receipt(
                &rig.session,
                original.epoch(),
                [meshes[0]].into_iter(),
                ReceiptFallback::Suppress
            )
            .unwrap()
    );
    let empty = rig.geometry.cut_snapshot();
    assert!(empty.is_empty());
    assert!(!rig.geometry.needs_paint());
    assert_eq!(rig.geometry.stats().limited_groups, 1);
    assert_eq!(rig.device.used().gpu, gpu);
    rig.prior_wakes();
    rig.quiet();

    assert!(rig.geometry.reset_receipt_limits(&rig.session).unwrap());
    assert!(rig.geometry.needs_paint());
    assert_eq!(rig.geometry.cut().epoch(), empty.epoch() + 1);
    assert_eq!(
        meshes.map(|mesh| rig.geometry.cut().pages(mesh).unwrap()[0]
            .candidate
            .lease()
            .id()),
        allocation
    );
    assert_eq!(rig.geometry.stats().requested_pages, requested);
    assert_eq!(rig.geometry.stats().limited_groups, 0);
    rig.draw(true, true);
    assert!(!rig.geometry.needs_paint());
    rig.prior_wakes();
    rig.quiet();
}

fn ready_window_rig() -> Option<(Rig, [MeshHandle; 2])> {
    let mut rig = Rig::new(packed(&authored_pair(), None), 4096, 11)?;
    rig.bind().unwrap();
    rig.upload();
    rig.upload();
    let meshes = [rig.mesh(0), rig.mesh(1)];
    let roots = rig.geometry.cut_snapshot();
    let mut draw = rig.session.begin_frame(GENERATION).unwrap();
    let pass = draw
        .add_pass(Phase::Draw, ExecutionLane::WGPU, &[])
        .unwrap();
    for mesh in meshes {
        let page = &roots.pages(mesh).unwrap()[0];
        let last = page.meshlets.last().unwrap();
        draw.record_geometry(
            pass,
            &page.candidate,
            0..last.first_vertex + last.vertex_count,
            0..last.first_index + last.index_count,
            true,
        )
        .unwrap();
    }
    draw.record_geometry_cut(roots.epoch()).unwrap();
    rig.submit(draw, true);
    rig.geometry.policy.max_view_samples = 8;
    rig.geometry.begin_view(9, true).unwrap();
    for (ordinal, mesh) in meshes.into_iter().enumerate() {
        let node = rig.scene.resolve(rig.instance.nodes()[ordinal]).unwrap();
        assert!(rig.geometry.observe(GeometrySample {
            view: 9,
            mesh,
            node,
            instance: 0,
            placement: None,
            population_revision: None,
            model: Mat4::IDENTITY,
            view_matrix: Mat4::IDENTITY,
            projection: Mat4::IDENTITY,
            extent: [640, 480],
            perspective: false,
            near: 0.1,
            bias: 1.0,
            color: true,
        }));
    }
    rig.geometry.finish_view(&rig.session, 9, true);
    Some((rig, meshes))
}

fn clamp_window(rig: &mut Rig, meshes: [MeshHandle; 2]) {
    let epoch = rig.geometry.cut().epoch();
    assert!(
        rig.geometry
            .limit_receipt(
                &rig.session,
                epoch,
                meshes.into_iter(),
                ReceiptFallback::RootsOnly,
            )
            .unwrap()
    );
}

fn bind_independent(rig: &mut Rig) -> CookedInstance {
    let asset = rig.scene.cooked_install(&rig.instance).unwrap().clone();
    let second = rig.scene.add_cooked(&asset).unwrap();
    rig.geometry
        .bind(&rig.session, &rig.scene, &second)
        .unwrap();
    second
}

#[test]
fn independent_roots_reclaim_one_hidden_ready_slot_per_service_grant() {
    use crate::streaming::session::PageClient;
    let Some((mut rig, meshes)) = ready_window_rig() else {
        return;
    };
    rig.until(|rig| rig.geometry.ready().count() == 4);
    let original = rig.geometry.stats();
    clamp_window(&mut rig, meshes);
    assert_eq!(rig.geometry.window_depth(), 4);
    assert!(rig.geometry.ready().next().is_none());
    assert!(!rig.geometry.may_advance(rig.session.texture_consumer()));
    assert_eq!(rig.geometry.stats().canceled_pages, original.canceled_pages);

    let second = bind_independent(&mut rig);
    rig.geometry.set_receipt_available(false);
    rig.session
        .service_with_pages(1, CEILING, &mut rig.geometry);
    assert_eq!(
        rig.geometry.stats().requested_pages,
        original.requested_pages
    );
    assert_eq!(rig.geometry.window_depth(), 4);
    assert!(!rig.geometry.may_advance(rig.session.texture_consumer()));
    rig.geometry.set_receipt_available(true);
    rig.session
        .service_with_pages(0, CEILING, &mut rig.geometry);
    assert_eq!(rig.geometry.window_depth(), 4);
    assert_eq!(rig.geometry.stats().canceled_pages, original.canceled_pages);
    assert!(
        rig.geometry.may_advance(rig.session.texture_consumer()),
        "a full hidden window must not strand an unrelated feasible root"
    );
    assert!(rig.geometry.runnable());
    rig.session
        .service_with_pages(1, CEILING, &mut rig.geometry);
    assert_eq!(rig.geometry.window_depth(), 3);
    assert_eq!(
        rig.geometry.stats().canceled_pages,
        original.canceled_pages + 1
    );
    assert_eq!(
        rig.geometry.stats().requested_pages,
        original.requested_pages
    );
    rig.session
        .service_with_pages(1, CEILING, &mut rig.geometry);
    assert_eq!(rig.geometry.window_depth(), 4);
    assert_eq!(
        rig.geometry.stats().requested_pages,
        original.requested_pages + 1
    );

    for _ in 0..2 {
        rig.upload();
    }
    for mesh in second.meshes() {
        assert!(
            rig.geometry
                .cut()
                .pages(rig.scene.resolve(*mesh).unwrap())
                .is_some()
        );
    }
    assert_eq!(
        rig.geometry.stats().requested_pages,
        original.requested_pages + 2
    );
    assert_eq!(
        rig.geometry.stats().canceled_pages,
        original.canceled_pages + 1
    );
    assert_eq!(rig.geometry.window_depth(), 3);
    assert_eq!(rig.geometry.cut().draw_page_count(), 4);
    assert!(rig.geometry.unbind(&rig.session, &rig.scene, &second));
    assert!(rig.geometry.reset_receipt_limits(&rig.session).unwrap());
    assert_eq!(rig.geometry.ready().count(), 3);
    for _ in 0..4 {
        rig.upload();
    }
    assert_eq!(
        rig.geometry.stats().requested_pages,
        original.requested_pages + 3
    );
    assert_eq!(rig.geometry.cut().draw_page_count(), 4);
    rig.prior_wakes();
    rig.quiet();
}

#[test]
fn partial_window_waits_for_real_cpu_relief_before_reclaiming_two_hidden_pages() {
    use crate::streaming::session::PageClient;
    let Some((mut rig, meshes)) = ready_window_rig() else {
        return;
    };
    rig.geometry.advance(rig.session.texture_consumer(), 2);
    super::throughput::deliver_window(&mut rig, 2);
    let ready = rig
        .geometry
        .ready_ids
        .iter()
        .flatten()
        .map(|&id| {
            let (install, page) = rig.geometry.locate(id).unwrap();
            let PageState::Ready(ready) = &rig.geometry.installs[install].pages[page].state else {
                panic!("detached payload missing");
            };
            ready.bytes_charge.bytes() + ready.metadata._charge.bytes()
        })
        .collect::<Vec<_>>();
    assert_eq!(ready.len(), 2);
    clamp_window(&mut rig, meshes);
    let _second = bind_independent(&mut rig);
    // Publish the added root obligations to diagnostics before fixing the
    // ledger boundary, without letting their requests consume a window slot.
    rig.geometry.set_receipt_available(false);
    rig.session
        .service_with_pages(1, CEILING, &mut rig.geometry);
    rig.geometry.set_receipt_available(true);
    let need = rig
        .geometry
        .root_room(rig.session.texture_consumer())
        .unwrap()
        .unwrap();
    let ledger = rig.geometry.retained.clone();
    let free = ledger.cap().cpu - ledger.used().cpu;
    let required = need.retained.cpu;
    let total = ready.iter().sum::<u64>();
    let smallest = ready.iter().min().copied().unwrap();
    let leave = required - total + smallest / 2;
    let hold = ledger.reserve(pages::cpu(free - leave)).unwrap();
    let extra = ledger.reserve(pages::cpu(smallest)).unwrap();
    let stats = rig.geometry.stats();
    rig.session
        .service_with_pages(8, CEILING, &mut rig.geometry);
    assert!(!rig.geometry.may_advance(rig.session.texture_consumer()));
    assert_eq!(rig.geometry.stats().canceled_pages, stats.canceled_pages);
    assert_eq!(rig.geometry.stats().requested_pages, stats.requested_pages);
    rig.prior_wakes();
    assert!(rig.wake.recv_timeout(Duration::from_millis(40)).is_err());

    drop(extra);
    rig.wake
        .recv_timeout(TIMEOUT)
        .expect("CPU relief for the whole reclaimable cohort");
    assert!(rig.geometry.may_advance(rig.session.texture_consumer()));
    rig.session
        .service_with_pages(1, CEILING, &mut rig.geometry);
    assert_eq!(rig.geometry.window_depth(), 1);
    assert_eq!(
        rig.geometry.stats().canceled_pages,
        stats.canceled_pages + 1
    );
    assert_eq!(rig.geometry.stats().requested_pages, stats.requested_pages);
    rig.session
        .service_with_pages(1, CEILING, &mut rig.geometry);
    assert_eq!(rig.geometry.window_depth(), 0);
    assert_eq!(
        rig.geometry.stats().canceled_pages,
        stats.canceled_pages + 2
    );
    assert_eq!(rig.geometry.stats().requested_pages, stats.requested_pages);
    rig.session
        .service_with_pages(1, CEILING, &mut rig.geometry);
    assert_eq!(
        rig.geometry.stats().requested_pages,
        stats.requested_pages + 1
    );
    drop(hold);
    rig.upload();
    rig.upload();
    assert_eq!(rig.geometry.cut().draw_page_count(), 4);
    rig.prior_wakes();
    rig.quiet();
}

#[test]
fn reducing_a_small_mixed_window_preserves_in_flight_clamped_captures() {
    use crate::streaming::session::PageClient;
    let Some((mut rig, meshes)) = ready_window_rig() else {
        return;
    };
    rig.geometry.window_limit = 2;
    rig.geometry.advance(rig.session.texture_consumer(), 2);
    super::throughput::deliver_window(&mut rig, 1);
    assert_eq!(rig.geometry.ready().count(), 1);
    assert_eq!(rig.geometry.captures.iter().flatten().count(), 1);
    clamp_window(&mut rig, meshes);
    let _second = bind_independent(&mut rig);
    let before = rig.geometry.stats();
    // The real worker delivery can't enter the callback at this grant.
    // Reclamation targets the sole detached Ready, not either worker request.
    rig.session.service_with_pages(1, 0, &mut rig.geometry);
    assert_eq!(rig.geometry.captures.iter().flatten().count(), 1);
    assert_eq!(rig.geometry.window_depth(), 1);
    assert_eq!(
        rig.geometry.stats().canceled_pages,
        before.canceled_pages + 1
    );
    assert_eq!(
        rig.geometry.stats().canceled_request_bytes,
        before.canceled_request_bytes
    );
    assert_eq!(rig.geometry.stats().requested_pages, before.requested_pages);
    rig.session.service_with_pages(1, 0, &mut rig.geometry);
    assert_eq!(rig.geometry.captures.iter().flatten().count(), 2);
    assert_eq!(
        rig.geometry.stats().requested_pages,
        before.requested_pages + 1
    );
    rig.upload();
    rig.upload();
    assert_eq!(
        rig.geometry.stats().requested_pages,
        before.requested_pages + 2
    );
    assert_eq!(
        rig.geometry.stats().canceled_pages,
        before.canceled_pages + 1
    );
    assert_eq!(rig.geometry.cut().draw_page_count(), 4);
}

#[test]
fn removing_an_install_rechecks_other_meshes_receipt_floor_without_a_camera_change() {
    let Some((mut rig, meshes)) = ready_window_rig() else {
        return;
    };
    let second = bind_independent(&mut rig);
    for _ in 0..4 {
        rig.upload();
    }
    rig.until(|rig| {
        meshes.iter().any(|&mesh| {
            rig.geometry.info(mesh).unwrap().fallback == Some(GeometryFailure::ReceiptCapacity)
        })
    });
    let limited = meshes
        .into_iter()
        .find(|&mesh| {
            rig.geometry.info(mesh).unwrap().fallback == Some(GeometryFailure::ReceiptCapacity)
        })
        .unwrap();
    assert_eq!(rig.geometry.cut().pages(limited).unwrap().len(), 1);
    assert_eq!(rig.geometry.stats().limited_groups, 1);
    let requests = rig.geometry.stats().requested_pages;
    rig.prior_wakes();
    rig.quiet();

    assert!(rig.geometry.unbind(&rig.session, &rig.scene, &second));
    assert_eq!(rig.geometry.info(limited).unwrap().fallback, None);
    rig.upload();
    rig.upload();
    assert_eq!(rig.geometry.cut().pages(limited).unwrap().len(), 2);
    assert_eq!(rig.geometry.stats().requested_pages, requests + 2);
    assert_eq!(rig.geometry.stats().limited_groups, 0);
    rig.prior_wakes();
    rig.quiet();
}
