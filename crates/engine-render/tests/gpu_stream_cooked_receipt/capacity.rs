use super::*;
use engine_render::streaming::texture::Rejection;

const CHAIN_BYTES: u64 = 19_136;

fn set_visibility(fixture: &mut Fixture, visible: bool) {
    fixture
        .scene
        .set_node_visible(fixture.instance.nodes()[0].handle(), visible)
        .unwrap();
}

fn prepared(max_uses: usize) -> Option<Fixture> {
    let context = context(wgpu::Features::empty())?;
    let mut f = Fixture::with_receipt_limits(context, 4096, max_uses);
    for index in 0..2 {
        f.request(index, 2);
        f.until_ready(index, false);
        let frame = f.encode();
        assert_eq!(publish(&mut f, frame), 1);
    }
    f.request(2, 2);
    f.until_ready(2, false);
    f.scene.set_camera(
        Camera::new(Projection::Orthographic {
            height: 3.0,
            near: 0.1,
            far: 20.0,
        })
        .looking_at(Vec3::new(0.0, 0.0, 3.0), Vec3::ZERO, Vec3::Y),
    );
    set_visibility(&mut f, true);
    Some(f)
}

fn publish(f: &mut Fixture, frame: EncodedFrame) -> usize {
    let (mut submitted, token, _) = f.submit(frame);
    let count = f
        .renderer
        .publish_stream_frame(&f.scene, &mut submitted)
        .unwrap();
    assert!(f.retirement.complete(token));
    count
}

fn normal_fallback_ranges() -> Vec<std::ops::Range<u64>> {
    // The fixture writes four variants per logical image. Variant 12 is
    // the raw fallback of the third texture (the probe's normal map).
    let pack = source(fixture::SOURCE, |path| fixture::write_pack(path).unwrap());
    Pack::open(pack, PackLimits::default())
        .unwrap()
        .entries()
        .iter()
        .filter(|entry| entry.key.variant == 12)
        .map(|entry| entry.offset..entry.offset + entry.stored)
        .collect()
}

fn reads_of(fixture: &Fixture, ranges: &[std::ops::Range<u64>]) -> usize {
    fixture
        .reads
        .snapshot()
        .iter()
        .filter(|read| ranges.contains(&read.range))
        .count()
}

#[test]
fn two_uses_draw_residents_without_restaging_the_blocked_upload() {
    let Some(mut f) = prepared(2) else {
        return;
    };
    let before = f.renderer.texture_stats().unwrap();
    let reads = f.hub.stats().successful_reads;
    let normal_ranges = normal_fallback_ranges();
    let normal_reads = reads_of(&f, &normal_ranges);
    assert!(normal_reads > 0);
    let mut redraws = 0;
    let mut serviced_coverage = 0;
    for _ in 0..8 {
        let report = f.renderer.service_streaming(&f.scene, 1, CEILING);
        redraws += usize::from(report.changed);
        serviced_coverage += usize::from(report.more);
        let frame = f.encode();
        assert_eq!(frame.stats.draw_calls, 1);
        assert_eq!(publish(&mut f, frame), 0);
        assert!(!f.renderer.cooked_frame_ready());
    }
    let end = f.renderer.texture_stats().unwrap();
    eprintln!(
        "max_uses=2 encodes=8 redraws={redraws} coverage_service_reports={serviced_coverage} read_delta={} staged_delta={} flushed_delta={} submitted_delta={} published_delta={} device={:?}",
        f.hub.stats().successful_reads - reads,
        end.staged_bytes - before.staged_bytes,
        end.flushed_bytes - before.flushed_bytes,
        end.submitted_bytes - before.submitted_bytes,
        end.published_bytes - before.published_bytes,
        end.device_used,
    );
    assert_eq!(redraws, 1);
    // The emissive map is an independent demand from ordinary view coverage.
    // Receipt backpressure should leave that CPU work runnable.
    let deadline = Instant::now() + TIMEOUT;
    loop {
        let report = f.renderer.service_streaming(&f.scene, 1, CEILING);
        assert!(!report.changed);
        if !report.more {
            break;
        }
        assert!(Instant::now() < deadline);
    }
    assert_eq!(reads_of(&f, &normal_ranges), normal_reads);
    assert_eq!(end.staged_bytes, before.staged_bytes);
    assert_eq!(end.flushed_bytes, before.flushed_bytes);
    assert_eq!(end.submitted_bytes, before.submitted_bytes);
    assert_eq!(end.published_bytes, before.published_bytes);
    assert_eq!(end.device_used.gpu, 2 * CHAIN_BYTES);
    assert_eq!(end.device_used.staging, 0);
    assert_eq!(f.info(2).state, TextureState::Ready);
    assert!(matches!(
        f.info(2).last_failure.unwrap().reason,
        Rejection::Capacity
    ));

    f.renderer.set_stream_upload_allowance(Some(CHAIN_BYTES));
    set_visibility(&mut f, false);
    assert!(f.renderer.service_streaming(&f.scene, 1, CEILING).changed);
    let frame = f.encode();
    assert_eq!(frame.stats.draw_calls, 0);
    assert_eq!(publish(&mut f, frame), 1);
    let hidden = f.renderer.texture_stats().unwrap();
    assert_eq!(hidden.staged_bytes - before.staged_bytes, CHAIN_BYTES);
    assert_eq!(hidden.flushed_bytes - before.flushed_bytes, CHAIN_BYTES);
    assert_eq!(hidden.submitted_bytes - before.submitted_bytes, CHAIN_BYTES);
    assert_eq!(hidden.published_bytes - before.published_bytes, CHAIN_BYTES);
    assert_eq!(reads_of(&f, &normal_ranges), normal_reads);
    let third = f.info(2).image.unwrap();
    assert!(!third.visible_use);

    // A view may require more reads than the receipt allows even with no
    // staged writes. It still draws using stable ordinary placeholders.
    set_visibility(&mut f, true);
    let frame = f.encode();
    assert_eq!(frame.stats.draw_calls, 1);
    assert_eq!(publish(&mut f, frame), 0);
    assert!(f.info(0).image.unwrap().visible_use);
    assert!(f.info(1).image.unwrap().visible_use);
    assert_eq!(f.info(2).image.unwrap(), third);
    assert_eq!(
        f.renderer.texture_stats().unwrap().device_used.gpu,
        3 * CHAIN_BYTES
    );
}

fn draw_with_one_write(max_uses: usize, visible_on_upload: bool) {
    let Some(mut f) = prepared(max_uses) else {
        return;
    };
    let before = f.renderer.texture_stats().unwrap();
    let reads = f.hub.stats().successful_reads;
    let frame = f.encode();
    assert_eq!(frame.stats.draw_calls, 1);
    assert_eq!(publish(&mut f, frame), 1);
    let upload = f.renderer.texture_stats().unwrap();
    assert_eq!(f.hub.stats().successful_reads, reads);
    assert_eq!(upload.staged_bytes - before.staged_bytes, CHAIN_BYTES);
    assert_eq!(upload.flushed_bytes - before.flushed_bytes, CHAIN_BYTES);
    assert_eq!(upload.submitted_bytes - before.submitted_bytes, CHAIN_BYTES);
    assert_eq!(upload.published_bytes - before.published_bytes, CHAIN_BYTES);
    assert_eq!(upload.device_used.gpu, 3 * CHAIN_BYTES);
    assert!(f.info(0).image.unwrap().visible_use);
    assert!(f.info(1).image.unwrap().visible_use);
    let image = f.info(2).image.unwrap();
    assert_eq!(image.visible_use, visible_on_upload);
    assert_eq!(image.source_base, 2);
    eprintln!(
        "max_uses={max_uses} staged={} flushed={} submitted={} published={} device={} same_frame_sample={visible_on_upload}",
        upload.staged_bytes - before.staged_bytes,
        upload.flushed_bytes - before.flushed_bytes,
        upload.submitted_bytes - before.submitted_bytes,
        upload.published_bytes - before.published_bytes,
        upload.device_used.gpu,
    );
    let frame = f.encode();
    assert_eq!(frame.stats.draw_calls, 1);
    assert_eq!(publish(&mut f, frame), 0);
    let later = f.info(2).image.unwrap();
    assert!(later.visible_use);
    assert_eq!(later.allocation, image.allocation);
    assert_eq!(later.view_epoch, image.view_epoch);
    assert_eq!(
        f.renderer.texture_stats().unwrap().staged_bytes,
        upload.staged_bytes
    );
}

#[test]
fn three_uses_upload_then_choose_the_image_on_the_next_draw() {
    draw_with_one_write(3, false);
}

#[test]
fn four_uses_record_the_upload_and_all_three_draw_reads() {
    draw_with_one_write(4, true);
}

#[test]
fn carried_upload_only_keeps_its_placeholder_until_publication() {
    let Some(mut f) = prepared(3) else {
        return;
    };
    let before = f.renderer.texture_stats().unwrap();
    let frame = f.encode();
    assert_eq!(frame.stats.draw_calls, 1);
    drop(frame);
    f.renderer.frame_dropped();
    f.uploads.defer_into(&mut f.deferred);
    f.renderer.set_stream_upload_allowance(Some(0));
    assert!(f.renderer.service_streaming(&f.scene, 1, CEILING).changed);

    let frame = f.encode();
    assert_eq!(frame.stats.draw_calls, 1);
    let (mut submitted, token, writes) = f.submit(frame);
    assert_eq!(writes.texture_writes, 6);
    assert_eq!(
        f.renderer
            .publish_stream_frame(&f.scene, &mut submitted)
            .unwrap(),
        1
    );
    let image = f.info(2).image.unwrap();
    assert!(!image.visible_use);
    assert!(f.retirement.complete(token));
    let after = f.renderer.texture_stats().unwrap();
    assert_eq!(after.staged_bytes - before.staged_bytes, CHAIN_BYTES);
    assert_eq!(after.flushed_bytes - before.flushed_bytes, CHAIN_BYTES);
    assert_eq!(after.submitted_bytes - before.submitted_bytes, CHAIN_BYTES);
    let frame = f.encode();
    assert_eq!(publish(&mut f, frame), 0);
    assert_eq!(f.info(2).image.unwrap().allocation, image.allocation);
    assert!(f.info(2).image.unwrap().visible_use);
}

#[test]
fn both_depth_phases_charge_shared_ranges_and_shadows_still_draw() {
    use engine_core::glam::Vec2;
    use engine_core::{Color, LocalLight, primitives};
    use engine_render::Node;

    let Some(mut f) = prepared(6) else {
        return;
    };
    let material = f.instance.materials()[0].handle();
    let mesh = f
        .scene
        .add_mesh(primitives::quad(Vec2::splat(0.3)))
        .unwrap();
    f.scene.add_node(Node::new(mesh, material));
    f.scene.add_light(
        LocalLight::point(Vec3::new(0.0, 0.0, 3.0), Color::WHITE, 8.0).with_shadows(true),
    );
    f.renderer.set_settings(RenderSettings {
        sample_count: 1,
        shadow_map_size: 64,
        local_shadow_map_size: 64,
        occlusion_culling: true,
        ..Default::default()
    });
    let before = f.renderer.texture_stats().unwrap();
    let frame = f.encode();
    assert_eq!(frame.stats.draw_calls, 2);
    assert_eq!(frame.stats.prepass_draw_calls, 4);
    assert_eq!(frame.stats.occlusion_culled_draws, 2);
    assert!(frame.stats.shadow_draw_calls > 0);
    assert!(frame.stats.local_shadow_draw_calls > 0);
    assert_eq!(publish(&mut f, frame), 0);
    assert_eq!(
        f.renderer.texture_stats().unwrap().staged_bytes,
        before.staged_bytes
    );
    assert!(!f.renderer.cooked_frame_ready());
    assert!(f.info(0).image.unwrap().visible_use);
    assert!(f.info(1).image.unwrap().visible_use);
    assert!(f.info(2).image.is_none());

    // With a single depth phase, the same draw ranges plus the upload
    // fit, but the new texture would need a read in both actual passes.
    f.renderer.set_settings(RenderSettings {
        sample_count: 1,
        depth_prepass: true,
        ..Default::default()
    });
    assert!(f.renderer.service_streaming(&f.scene, 1, CEILING).changed);
    let frame = f.encode();
    assert_eq!(frame.stats.prepass_draw_calls, 2);
    assert_eq!(publish(&mut f, frame), 1);
    assert!(!f.info(2).image.unwrap().visible_use);
    let frame = f.encode();
    assert_eq!(publish(&mut f, frame), 0);
    assert!(f.info(2).image.unwrap().visible_use);
}

#[test]
fn mixed_receipt_tracks_a_storage_read_on_a_color_disabled_draw() {
    use engine_core::{glam::Vec2, primitives};
    use engine_render::{Material, Node, RenderState};

    // Storage is required by the vertex shader even though this draw writes
    // only depth. Its lease belongs to the same receipt as the cooked draws.
    const WGSL: &str = r#"
@group(2) @binding(0) var<storage, read> value: vec4<f32>;

@vertex
fn vs_main(@location(0) position: vec3<f32>) -> @builtin(position) vec4<f32> {
    return vec4<f32>(position.xy, value.x * 0.002, 1.0);
}

@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return vec4<f32>(1.0);
}
"#;
    let Some(mut f) = prepared(3) else {
        return;
    };
    let shader = f.scene.add_shader("receipt depth storage", WGSL).unwrap();
    let material = f
        .scene
        .add_material(
            Material::custom(shader)
                .with_buffer(f.buffer)
                .with_render_state(RenderState {
                    color_write: false,
                    ..RenderState::default()
                }),
        )
        .unwrap();
    let mesh = f
        .scene
        .add_mesh(primitives::quad(Vec2::splat(0.5)))
        .unwrap();
    f.scene.add_node(Node::new(mesh, material));
    f.bind_buffer();
    f.until_ready(2, true);
    f.renderer.set_stream_upload_allowance(Some(16));
    let before = f.renderer.texture_stats().unwrap();

    let frame = f.encode();
    assert_eq!(frame.stats.draw_calls, 2);
    let (mut submitted, token, writes) = f.submit(frame);
    assert_eq!(writes.texture_writes, 0);
    assert_eq!(
        f.renderer
            .publish_stream_frame(&f.scene, &mut submitted)
            .unwrap(),
        1
    );
    assert_eq!(f.renderer.streaming_stats().unwrap().resident_buffers, 1);
    assert_eq!(f.renderer.trim_streaming(0), 0);
    assert!(f.retirement.complete(token));
    assert_eq!(
        f.renderer.texture_stats().unwrap().staged_bytes,
        before.staged_bytes
    );
    assert!(f.info(2).image.is_none());

    // All other candidates exceed the current grant. Only the buffer's
    // upload-only publication makes this report request a repaint.
    assert!(f.renderer.service_streaming(&f.scene, 1, CEILING).changed);
    let frame = f.encode();
    assert_eq!(frame.stats.draw_calls, 2);
    let (mut submitted, token, _) = f.submit(frame);
    assert_eq!(
        f.renderer
            .publish_stream_frame(&f.scene, &mut submitted)
            .unwrap(),
        0
    );
    assert_eq!(f.renderer.trim_streaming(0), 0);
    assert!(f.retirement.complete(token));
}

#[test]
fn readback_counts_its_copy_alongside_the_upload_and_draw() {
    use engine_render::{Engine, EngineConfig};

    let Some(context) = context(wgpu::Features::empty()) else {
        return;
    };
    let mut engine =
        Engine::from_context(context, None, (32, 32), EngineConfig::default()).unwrap();
    let hub = StreamHub::new(budgets(), StreamLimits::default()).unwrap();
    hub.open(
        source(fixture::SOURCE, |path| fixture::write_pack(path).unwrap()),
        PackLimits::default(),
    )
    .unwrap();
    let thread = std::thread::current();
    let consumer = hub.subscribe(Arc::new(move || thread.unpark())).unwrap();
    let mut limits = SessionLimits::default();
    limits.max_uses = 2;
    engine
        .attach_streaming(StreamSession::new(consumer, budgets(), limits).unwrap())
        .unwrap();
    engine.enable_cooked(TextureLimits::default()).unwrap();
    let ticket = engine
        .request_cooked(fixture::SOURCE, fixture::ASSET)
        .unwrap();
    let deadline = Instant::now() + TIMEOUT;
    let instance = loop {
        engine.service_streaming(8, CEILING);
        if let Some(instance) = engine.install_cooked(ticket).unwrap() {
            break instance;
        }
        assert!(Instant::now() < deadline);
        std::thread::park_timeout(Duration::from_millis(1));
    };
    engine.scene_mut().set_camera(
        Camera::new(Projection::Orthographic {
            height: 3.0,
            near: 0.1,
            far: 20.0,
        })
        .looking_at(Vec3::new(0.0, 0.0, 3.0), Vec3::ZERO, Vec3::Y),
    );
    for node in &instance.nodes()[1..] {
        engine
            .scene_mut()
            .set_node_visible(node.handle(), false)
            .unwrap();
    }

    let texture = loop {
        engine.render_to_image(32, 32).unwrap();
        if let Some(texture) = instance.textures().iter().find(|&&texture| {
            engine
                .resident_info(texture)
                .is_some_and(|info| info.image.is_some())
        }) {
            break *texture;
        }
        assert!(Instant::now() < deadline);
        std::thread::park_timeout(Duration::from_millis(1));
    };
    let producer = engine.resident_info(texture).unwrap().image.unwrap();
    assert!(!producer.visible_use);
    let bytes = engine.texture_stats().unwrap().published_bytes;
    assert_eq!(bytes, CHAIN_BYTES);

    for _ in 0..8 {
        let image = engine.render_to_image(32, 32).unwrap();
        assert_eq!((image.width, image.height), (32, 32));
    }
    let stats = engine.texture_stats().unwrap();
    assert_eq!(stats.staged_bytes, bytes);
    assert_eq!(stats.flushed_bytes, bytes);
    assert_eq!(stats.submitted_bytes, bytes);
    assert_eq!(stats.published_bytes, bytes);
    let sampled = engine.resident_info(texture).unwrap().image.unwrap();
    assert_eq!(sampled.allocation, producer.allocation);
    assert!(sampled.visible_use);
    assert!(engine.context().errors().take().is_empty());
}

#[test]
fn deferred_mask_upload_then_two_shadow_layers_under_two_use_capacity() {
    use engine_core::glam::Vec2;
    use engine_core::{Color, DirectionalLight, LocalLight, primitives};
    use engine_render::{Node, ShadowSettings};

    let Some(context) = context(wgpu::Features::empty()) else {
        return;
    };
    let mut f = Fixture::with_receipt_limits(context, 4096, 2);
    // The fixture's masked PBR material also binds the cooked emissive
    // variant. Only the base texture should be pinned by its shadow pass.
    f.request(3, 2);
    f.until_ready(3, false);
    let warmup = f.encode();
    assert_eq!(publish(&mut f, warmup), 1);

    f.renderer.set_settings(RenderSettings {
        sample_count: 1,
        shadow_map_size: 256,
        local_shadow_map_size: 256,
        ..RenderSettings::default()
    });
    f.scene.set_shadows(ShadowSettings {
        distance: 12.0,
        cascades: 1,
        ..ShadowSettings::default()
    });
    f.scene
        .set_camera(Camera::orthographic(2.4, 0.1, 30.0).looking_at(
            Vec3::Y * 6.0,
            Vec3::ZERO,
            Vec3::NEG_Z,
        ));
    f.scene.set_directional(DirectionalLight::new(
        Vec3::new(1.0, -1.0, 0.0),
        Color::WHITE,
        1.0,
    ));
    let spot = Vec3::new(-4.0, 4.0, 0.0);
    f.scene.add_light(
        LocalLight::spot(spot, -spot, Color::WHITE, 20.0, 0.5, 0.7)
            .with_range(12.0)
            .with_shadows(true),
    );
    let mesh = f
        .scene
        .add_mesh(primitives::plane(Vec2::splat(1.2), 1))
        .unwrap();
    f.scene.add_node(
        Node::new(mesh, f.instance.materials()[1].handle())
            .with_transform(Mat4::from_translation(Vec3::new(-2.0, 2.0, 0.0))),
    );

    f.request(4, 2);
    f.until_ready(4, false);
    let before = f.renderer.texture_stats().unwrap();
    let first = f.encode();
    assert_eq!(
        (
            first.stats.draw_calls,
            first.stats.shadow_draw_calls,
            first.stats.local_shadow_draw_calls
        ),
        (0, 1, 1)
    );
    drop(first);
    f.renderer.frame_dropped();
    f.uploads.defer_into(&mut f.deferred);
    f.renderer.set_stream_upload_allowance(Some(0));
    f.renderer.service_streaming(&f.scene, 1, CEILING);

    // The fallback mask still draws into both layers during the carried
    // upload. Sampling the new texture twice would exceed capacity.
    let carried = f.encode();
    assert_eq!(
        (
            carried.stats.draw_calls,
            carried.stats.shadow_draw_calls,
            carried.stats.local_shadow_draw_calls
        ),
        (0, 1, 1)
    );
    let (mut submitted, token, writes) = f.submit(carried);
    assert_eq!(writes.texture_writes, 6);
    assert_eq!(
        f.renderer
            .publish_stream_frame(&f.scene, &mut submitted)
            .unwrap(),
        1
    );
    let mask = f.info(4).image.unwrap();
    assert!(!mask.visible_use);
    assert!(f.retirement.complete(token));

    // No writes in the next frame. Its two shadow reads must retain the
    // same allocation until the queue retires.
    let resident = f.encode();
    assert_eq!(
        (
            resident.stats.draw_calls,
            resident.stats.shadow_draw_calls,
            resident.stats.local_shadow_draw_calls
        ),
        (0, 1, 1)
    );
    let (mut submitted, token, writes) = f.submit(resident);
    assert_eq!(writes.texture_writes, 0);
    assert_eq!(
        f.renderer
            .publish_stream_frame(&f.scene, &mut submitted)
            .unwrap(),
        0
    );
    let after = f.renderer.texture_stats().unwrap();
    assert_eq!(after.staged_bytes - before.staged_bytes, CHAIN_BYTES);
    assert_eq!(after.submitted_bytes - before.submitted_bytes, CHAIN_BYTES);
    assert_eq!(
        f.renderer.trim_streaming(0),
        CHAIN_BYTES,
        "the unused emissive allocation can retire"
    );
    assert_eq!(f.info(4).image.unwrap().allocation, mask.allocation);
    assert!(f.retirement.complete(token));
    assert_eq!(f.renderer.trim_streaming(0), CHAIN_BYTES);
    assert!(f.info(4).image.is_none());
}
