// Test-only controls and readback around the production ScenePainter and host.
mod capture;
mod host;
mod source;

#[path = "../../../engine-render/examples/cooked_streaming/fixture.rs"]
mod fixture;
#[path = "../../../engine-render/tests/stream_texture_demand/reference.rs"]
mod reference;

use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use engine_core::math::Vec3;
use engine_core::{AmbientLight, Camera, Color, DirectionalLight};
use engine_ios::{
    CloseReason, Halt, HostConfig, Phase, RenderMode, SceneClient, ScenePainter,
    ScenePainterConfig, State, app_phase, close, configure, configure_with_textures, diagnostics,
    request_frame, simulate_device_loss, status,
};
use engine_render::streaming::manifest::AssetManifest;
use engine_render::streaming::session::SessionLimits;
use engine_render::streaming::texture::{ResidentImage, TextureStats};
use engine_render::streaming::{Budget, Cost, Pack, PackLimits, SourceId, StreamHub, StreamLimits};
use engine_render::{Engine, EngineConfig, GpuConfig, RenderSettings};

use capture::{CaptureColor, Captures};
use fixture::{ASSET, SOURCE};
use host::{App, wait};
use source::{FixtureFile, ObservedSource, Read, ReadLog};

const SIDE: u32 = 1024;
const BOUND: Duration = Duration::from_secs(12);
const QUIET: Duration = Duration::from_millis(100);
const CLEAR: Color = Color::new(0.025, 0.036, 0.055, 1.0);
const FAR: f32 = 16.0;
const NEAR: f32 = 1.0;
const CAP: Cost = Cost {
    cpu: 32 << 20,
    staging: 2 << 20,
    gpu: 4 << 20,
    slots: 128,
};
const COMPRESSION: wgpu::Features = wgpu::Features::TEXTURE_COMPRESSION_ASTC
    .union(wgpu::Features::TEXTURE_COMPRESSION_ASTC_HDR)
    .union(wgpu::Features::TEXTURE_COMPRESSION_BC)
    .union(wgpu::Features::TEXTURE_COMPRESSION_ETC2);

#[derive(Clone, Copy, Debug)]
#[allow(
    dead_code,
    reason = "first configuration selects one mode per integration binary"
)]
pub(super) enum Mode {
    Native,
    Raw,
}

impl Mode {
    fn wanted(self) -> wgpu::Features {
        match self {
            Self::Native => wgpu::Features::TEXTURE_COMPRESSION_ASTC,
            Self::Raw => wgpu::Features::empty(),
        }
    }

    fn choice(self) -> usize {
        match self {
            Self::Native => 0,
            Self::Raw => 3,
        }
    }
}

fn camera(zoom: f32) -> Camera {
    let center = Vec3::new(0.0, -0.465, 0.0);
    Camera::orthographic(2.277 * zoom, 0.01, 4.0).looking_at(
        center + Vec3::Z * 2.0,
        center,
        Vec3::Y,
    )
}

fn ambient() -> AmbientLight {
    AmbientLight::new(Color::WHITE, 0.25)
}

fn sunlight() -> DirectionalLight {
    DirectionalLight::new(Vec3::new(-0.3, -0.4, -1.0), Color::WHITE, 2.0)
}

fn settings() -> RenderSettings {
    RenderSettings {
        sample_count: 1,
        ..RenderSettings::default()
    }
}

fn open(app: &App) {
    let before = status().presented;
    wait("CAMetalLayer presents on open", || {
        app.show();
        status().presented > before
    });
}

fn coherent(client: &SceneClient, source: SourceId, base: u32) -> Option<Vec<ResidentImage>> {
    (0..5)
        .map(|index| {
            let info = client.cooked_texture_info(source, ASSET, index)?;
            assert_eq!(
                (info.source, info.asset, info.logical_index),
                (source, ASSET, index)
            );
            let image = info.image?;
            (image.source_base == base && image.visible_use).then_some(image)
        })
        .collect()
}

fn assert_chain(
    client: &SceneClient,
    images: &[ResidentImage],
    manifest: &AssetManifest,
    mode: Mode,
    base: u32,
) {
    let formats = match mode {
        Mode::Native => [166, 161, 157, 166, 158],
        Mode::Raw => [43, 37, 37, 43, 43],
    };
    for (index, image) in images.iter().enumerate() {
        let info = client
            .cooked_texture_info(SOURCE, ASSET, index as u32)
            .unwrap();
        assert_eq!(info.fallback, matches!(mode, Mode::Raw));
        assert_eq!(info.image.as_ref(), Some(image));
        let variant = manifest.textures[index]
            .candidates()
            .nth(mode.choice())
            .unwrap();
        let encoding = variant.encoding.validate_native().unwrap();
        assert_eq!(image.encoding, encoding);
        assert_eq!(image.variant, variant.key);
        assert_eq!(
            image.variant.variant,
            (4 * index + mode.choice() + 1) as u32
        );
        assert_eq!(image.encoding.format.vk_format(), formats[index]);
        assert_eq!(image.format, encoding.format.wgpu_format().unwrap());
        assert_eq!(image.variant_dimensions, [240; 2]);
        assert_eq!(image.extent, [240 >> base; 2]);
        assert_eq!(
            (image.source_base, image.last_level, image.mip_count),
            (base, 7, 8 - base)
        );
        assert!(image.visible_use);
    }
}

fn wait_pixels(app: &App, label: &str) -> Vec<u8> {
    let mut pixels = None;
    wait(label, || {
        pixels = app.capture();
        pixels.is_some()
    });
    pixels.unwrap()
}

fn equal_pixels(phase: &str, visible: &[u8], reference: &[u8]) {
    assert_eq!(visible.len(), (SIDE * SIDE * 4) as usize);
    assert_eq!(visible.len(), reference.len());
    let (mut max_rgb, mut alpha_mismatches, mut visible_pixels, mut right_pixels) = (0, 0, 0, 0);
    for (index, (actual, expected)) in visible
        .as_chunks::<4>()
        .0
        .iter()
        .zip(reference.as_chunks::<4>().0.iter())
        .enumerate()
    {
        if actual != &visible[..4] {
            visible_pixels += 1;
            right_pixels += usize::from(index % SIDE as usize > SIDE as usize / 2);
        }
        for channel in 0..3 {
            max_rgb = max_rgb.max(actual[channel].abs_diff(expected[channel]));
        }
        alpha_mismatches += usize::from(actual[3] != expected[3]);
    }
    let hash = visible
        .iter()
        .fold(0xcbf2_9ce4_8422_2325_u64, |hash, &byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
        });
    println!(
        "pixels {phase}: {visible_pixels} nonclear ({right_pixels} in right half), max RGB delta {max_rgb}, alpha mismatches {alpha_mismatches}, fnv1a64 {hash:016x}"
    );
    assert!(right_pixels > 20 && visible_pixels - right_pixels > 20);
    assert_eq!(alpha_mismatches, 0, "{phase}");
    // Separate materials use separate shader layouts. Allow one quantization unit of RGB.
    assert!(
        max_rgb <= 1,
        "{phase} differed from independently preloaded chain by {max_rgb}"
    );
}

fn quiet(app: &App, client: &SceneClient, hub: &StreamHub, reads: &ReadLog, label: &str) {
    let before = status().presented;
    let committed = diagnostics().unwrap().ledger.committed;
    let counters = hub.stats();
    let old_reads = reads.snapshot();
    let encoded = client.stats().frames_encoded;
    let services = app.services();
    thread::sleep(QUIET);
    assert_eq!(status().presented, before, "{label}");
    assert_eq!(
        diagnostics().unwrap().ledger.committed,
        committed,
        "{label}"
    );
    assert_eq!(client.stats().frames_encoded, encoded, "{label}");
    assert_eq!(hub.stats(), counters, "{label}");
    assert_eq!(reads.snapshot(), old_reads, "{label}");
    println!(
        "quiet {label}: 0 reads, frames or commits in {} ms; {} painter service calls",
        QUIET.as_millis(),
        app.services() - services
    );
}

fn verified_reads(
    pack: &Pack,
    manifest: &AssetManifest,
    mode: Mode,
    reads: &ReadLog,
    hub: &StreamHub,
    base: u32,
) -> u64 {
    let read = |key| {
        let entry = pack.entry(key).unwrap();
        Read::complete(entry.offset, entry.stored)
    };
    let mut expected = vec![
        Read::complete(0, 64),
        Read::complete(64, pack.entries().len() as u64 * 80),
        read(ASSET.manifest_key()),
        read(manifest.geometry.unwrap().page_key(ASSET)),
    ];
    let mut mip_bytes = 0;
    for texture in &manifest.textures {
        let variant = texture.candidates().nth(mode.choice()).unwrap();
        expected.push(read(variant.key.prefix_key()));
        for level in base..8 {
            let page = read(variant.key.mip_key(level));
            mip_bytes += page.bytes;
            expected.push(page);
        }
    }
    let mut observed = reads.snapshot();
    observed.sort_unstable();
    expected.sort_unstable();
    assert_eq!(
        observed, expected,
        "exact selected file intervals, no extra variants or levels"
    );
    let measured = hub.stats();
    assert_eq!(measured.successful_reads, expected.len() as u64);
    assert_eq!(
        measured.read_bytes,
        expected.iter().map(|entry| entry.bytes).sum::<u64>()
    );
    assert_eq!(measured.unknown_reads, 0);
    println!(
        "reads base={base}: {} exact reads, {} file bytes, {mip_bytes} selected mip bytes",
        measured.successful_reads, measured.read_bytes
    );
    mip_bytes
}

fn assert_device(stats: &TextureStats, mode: Mode) {
    assert_eq!(stats.wanted, mode.wanted());
    assert_eq!(stats.enabled & COMPRESSION, mode.wanted());
    assert!(
        stats
            .offered
            .contains(wgpu::Features::TEXTURE_COMPRESSION_ASTC)
    );
    assert!(stats.max_texture_dimension_2d >= SIDE);
}

fn idle_slot(app: &App, hub: &StreamHub, phase: &str) {
    wait(phase, || {
        app.session().is_some_and(|session| {
            session.held_frames == 0
                && session.quarantined_frames == 0
                && session.device.staging == 0
        }) && hub.stats().jobs == 0
            && diagnostics().unwrap().frames_in_flight == 0
    });
}

pub(super) fn run(mode: Mode) {
    let config = HostConfig {
        render_mode: RenderMode::OnDemand,
        ..HostConfig::default()
    };
    let mut independent = Engine::new_headless_with_textures(
        &GpuConfig {
            backends: wgpu::Backends::METAL,
            ..GpuConfig::default()
        },
        EngineConfig {
            headless_size: (SIDE, SIDE),
            headless_format: capture::FORMAT,
            render: settings(),
            ..EngineConfig::default()
        },
        mode.wanted(),
    )
    .expect("real macOS Metal adapter and test reference device");
    let adapter = independent.context().adapter_info();
    let offered = independent
        .context()
        .texture_capabilities()
        .caps()
        .adapter_features;
    println!(
        "apple {mode:?}: {} {:?} offered={offered:?}",
        adapter.name, adapter.backend
    );
    assert_eq!(adapter.backend, wgpu::Backend::Metal);
    if !offered.contains(wgpu::Features::TEXTURE_COMPRESSION_ASTC) {
        assert_ne!(
            std::env::var("W3D_REQUIRE_GPU").as_deref(),
            Ok("1"),
            "required ASTC coverage unavailable on {adapter:?}"
        );
        eprintln!("ASTC unavailable on {adapter:?}; cannot verify required same-adapter contrast");
        return;
    }
    match mode {
        Mode::Native => {
            assert!(configure_with_textures(config, mode.wanted()));
            assert!(!configure(config));
        }
        Mode::Raw => {
            assert!(configure(config));
            assert!(!configure_with_textures(
                config,
                wgpu::Features::TEXTURE_COMPRESSION_ASTC
            ));
        }
    }
    app_phase(Phase::Active);
    independent.scene_mut().set_clear_color(CLEAR);
    independent.scene_mut().set_ambient(ambient());
    independent.scene_mut().set_directional(sunlight());

    let file = FixtureFile::new();
    let (pack, manifest) = file.directory();
    let variant = manifest.textures[0]
        .candidates()
        .nth(mode.choice())
        .unwrap();
    let first_mip = pack.entry(variant.key.mip_key(7)).unwrap();
    let (mut source, reads) = ObservedSource::new(file.source(SOURCE));
    let delayed = source.gate(vec![first_mip.offset]);
    let global = Budget::new(CAP);
    let device = Budget::new(CAP);
    let hub = StreamHub::new(global.clone(), StreamLimits::default()).unwrap();
    let (mut painter, mut client) = ScenePainter::new(ScenePainterConfig {
        render: settings(),
        ..ScenePainterConfig::default()
    });
    let mut limits = SessionLimits::default();
    limits.max_frames = 1;
    painter
        .attach_streaming(&hub, device.clone(), limits)
        .unwrap();
    client.set_clear_color(CLEAR).unwrap();
    client.set_ambient_light(ambient()).unwrap();
    client.set_directional_light(sunlight()).unwrap();
    client.set_camera(camera(FAR)).unwrap();
    let captures = Captures::default();
    client.set_frame_hooks(Some(Box::new(CaptureColor(captures.clone()))));
    let app = App::new(painter, captures);
    open(&app);
    let ordinary = wait_pixels(&app, "uncooked default frame");
    assert!(
        ordinary
            .as_chunks::<4>()
            .0
            .iter()
            .all(|pixel| pixel == &ordinary[..4])
    );
    assert!(client.texture_stats().is_none());
    assert!(client.cooked_texture_info(SOURCE, ASSET, 0).is_none());
    assert_eq!(device.used(), Cost::default());

    let reserved = device
        .reserve(Cost {
            gpu: CAP.gpu,
            ..Cost::default()
        })
        .unwrap();
    assert_eq!(
        hub.open(Arc::new(source), PackLimits::default()).unwrap(),
        SOURCE
    );
    let requested = client.stats().requested;
    app.enable(SOURCE);
    wait("asset installed under texture GPU pressure", || {
        client.cooked_texture_info(SOURCE, ASSET, 0).is_some()
            && client.stats().nodes_drawn == 3
            && hub.stats().jobs == 0
    });
    assert!(
        client
            .cooked_texture_info(SOURCE, ASSET, 0)
            .unwrap()
            .image
            .is_none()
    );
    assert_eq!(device.used().gpu, CAP.gpu);
    assert_eq!(client.texture_stats().unwrap().submitted_bytes, 0);
    assert!(delayed.entered.try_recv().is_err());
    drop(reserved);
    assert_eq!(
        delayed.entered.recv_timeout(BOUND).unwrap(),
        (first_mip.offset, first_mip.stored)
    );
    delayed.release.send(()).unwrap();
    wait("all five tails visibly published", || {
        coherent(&client, SOURCE, 2).is_some()
    });
    idle_slot(&app, &hub, "tail completion");
    let images = coherent(&client, SOURCE, 2).unwrap();
    assert_chain(&client, &images, &manifest, mode, 2);
    assert_eq!(client.stats().nodes_drawn, 3);
    assert_eq!(client.stats().requested, requested);
    let tail = client.texture_stats().unwrap();
    assert_device(&tail, mode);
    let tail_bytes = verified_reads(&pack, &manifest, mode, &reads, &hub, 2);
    assert_eq!(
        tail_bytes,
        if matches!(mode, Mode::Native) {
            17_552
        } else {
            95_680
        }
    );
    for count in [
        tail.fresh_mip_bytes,
        tail.delivered_mip_bytes,
        tail.captured_mip_bytes,
        tail.staged_bytes,
        tail.flushed_bytes,
        tail.submitted_bytes,
        tail.published_bytes,
        tail.resident_gpu_bytes,
        device.used().gpu,
    ] {
        assert_eq!(count, tail_bytes);
    }
    assert_eq!(tail.newly_visible_images, 5);
    assert_eq!(tail.retained_tail_gpu_bytes, 0);
    independent.scene_mut().set_camera(camera(FAR));
    let preloaded = reference::draw(&independent, &pack, &manifest, mode.choice(), 2);
    equal_pixels(
        "first visible tail",
        &wait_pixels(&app, "tail pixels"),
        &preloaded.pixels,
    );
    quiet(&app, &client, &hub, &reads, "tail");

    let tail_file_bytes = hub.stats().read_bytes;
    let held = app.hold_staged(tail.staged_bytes);
    client.set_camera(camera(NEAR)).unwrap();
    let (recorded, prepared) = held.entered.recv_timeout(BOUND).expect("HD image recorded");
    assert_eq!(recorded.held_frames, 1);
    assert_eq!(recorded.quarantined_frames, 0);
    assert!(recorded.device.gpu > tail_bytes);
    assert!(recorded.device.staging > 0);
    assert_eq!(prepared.flushed_bytes, tail_bytes);
    assert_eq!(coherent(&client, SOURCE, 2).unwrap(), images);
    let preclose = diagnostics().unwrap();
    let dropped = client.stats().frames_dropped;
    close(CloseReason::Resign);
    app_phase(Phase::Background);
    held.release();
    wait("background closes before any HD admission", || {
        client.stats().frames_dropped > dropped
    });
    assert_eq!(
        diagnostics().unwrap().ledger.committed,
        preclose.ledger.committed
    );
    assert_eq!(client.texture_stats().unwrap().submitted_bytes, tail_bytes);
    assert!(client.stats().deferred_bytes > 0);
    assert_eq!(coherent(&client, SOURCE, 2).unwrap(), images);

    let deadline = Instant::now() + BOUND - Duration::from_millis(250);
    wait("closed epoch settles pending CPU deliveries", || {
        let stream = hub.stats();
        assert!(
            Instant::now() < deadline,
            "closed CPU queues: {stream:?}; session={:?}; cooked={:?}; userspace={:?}",
            app.session(),
            client.texture_stats(),
            client.stats()
        );
        diagnostics().unwrap().closed_out > preclose.closed_out
            && stream.jobs == 0
            && stream.deliveries == 0
            && stream.subscriptions == 0
    });
    quiet(
        &app,
        &client,
        &hub,
        &reads,
        "unadmitted HD during background",
    );
    let closed = client.texture_stats().unwrap();
    let closed_mip_bytes = tail_bytes + (hub.stats().read_bytes - tail_file_bytes);
    assert!(closed_mip_bytes >= closed.fresh_mip_bytes);
    assert_eq!(hub.stats().unknown_reads, 0);

    app_phase(Phase::Active);
    open(&app);
    wait("all HD textures become visible after reopening", || {
        coherent(&client, SOURCE, 0).is_some()
    });
    idle_slot(&app, &hub, "HD completion");
    let detailed = coherent(&client, SOURCE, 0).unwrap();
    assert_chain(&client, &detailed, &manifest, mode, 0);
    for (tail, detail) in images.iter().zip(&detailed) {
        assert_ne!(detail.allocation, tail.allocation);
        assert!(detail.view_epoch > tail.view_epoch);
    }
    let full_bytes = verified_reads(&pack, &manifest, mode, &reads, &hub, 0);
    let level_one_bytes: u64 = manifest
        .textures
        .iter()
        .map(|texture| {
            let variant = texture.candidates().nth(mode.choice()).unwrap();
            pack.entry(variant.key.mip_key(1)).unwrap().stored
        })
        .sum();
    let total_expected = tail_bytes + (tail_bytes + level_one_bytes) + full_bytes;
    let detail = client.texture_stats().unwrap();
    assert_device(&detail, mode);
    let canceled_fresh = closed_mip_bytes - closed.fresh_mip_bytes;
    let recaptured = detail.delivered_mip_bytes - full_bytes;
    println!(
        "mip attribution: physical={full_bytes} fresh={} shared={} delivered={} captured={} canceled_before_reopen={canceled_fresh} recaptured_after_close={recaptured} stale={} staged={} flushed={} submitted={}",
        detail.fresh_mip_bytes,
        detail.shared_mip_bytes,
        detail.delivered_mip_bytes,
        detail.captured_mip_bytes,
        detail.discarded_late_bytes,
        detail.staged_bytes,
        detail.flushed_bytes,
        detail.submitted_bytes
    );
    assert_eq!(detail.fresh_mip_bytes + canceled_fresh, full_bytes);
    assert_eq!(detail.shared_mip_bytes, canceled_fresh + recaptured);
    assert_eq!(
        detail.fresh_mip_bytes + detail.shared_mip_bytes,
        detail.delivered_mip_bytes
    );
    assert!(recaptured <= closed.captured_mip_bytes - tail_bytes);
    assert_eq!(detail.captured_mip_bytes, detail.delivered_mip_bytes);
    assert_eq!(detail.resident_gpu_bytes, full_bytes);
    assert_eq!(detail.retained_tail_gpu_bytes, tail_bytes);
    assert_eq!(device.used().gpu, full_bytes + tail_bytes);
    assert_eq!(
        detail.staged_bytes - detail.flushed_bytes,
        prepared.staged_bytes - tail.staged_bytes
    );
    assert_eq!(detail.flushed_bytes, total_expected);
    assert_eq!(detail.submitted_bytes, total_expected);
    assert_eq!(detail.published_bytes, total_expected);
    assert_eq!(client.stats().deferred_bytes, 0);
    independent.scene_mut().set_camera(camera(NEAR));
    let full_reference = reference::draw(&independent, &pack, &manifest, mode.choice(), 0);
    equal_pixels(
        "reopened full",
        &wait_pixels(&app, "HD pixels"),
        &full_reference.pixels,
    );
    quiet(&app, &client, &hub, &reads, "full");

    drop(independent);
    lifecycle(
        app,
        client,
        hub,
        global,
        device,
        file,
        pack,
        mode,
        full_reference.pixels,
        reads,
    );
}

#[allow(clippy::too_many_arguments)]
fn lifecycle(
    app: App,
    mut client: SceneClient,
    hub: StreamHub,
    global: Budget,
    device: Budget,
    file: FixtureFile,
    pack: Pack,
    mode: Mode,
    full_reference: Vec<u8>,
    reads: ReadLog,
) {
    let before_hide = status().presented;
    app.tick(true, (SIDE, SIDE));
    client.set_camera(camera(FAR)).unwrap();
    wait("hidden edit applied", || {
        client.stats().queued_commands == 0
    });
    app.tick(false, (0, 0));
    quiet(&app, &client, &hub, &reads, "hidden and zero size");
    assert_eq!(status().presented, before_hide);
    client.set_camera(camera(NEAR)).unwrap();
    open(&app);
    equal_pixels(
        "resumed",
        &wait_pixels(&app, "resumed pixels"),
        &full_reference,
    );

    let old_device = app.device_generation();
    let old_generation = client
        .cooked_texture_info(SOURCE, ASSET, 0)
        .unwrap()
        .device_generation;
    assert!(old_device > 0);
    let replacement = Budget::new(CAP);
    app.replace_budget(replacement.clone());
    simulate_device_loss();
    wait("simulated device loss", || {
        status().state == State::DeviceLost
    });
    assert!(client.cooked_texture_info(SOURCE, ASSET, 0).is_none());
    app.retire();
    assert_eq!(device.used(), Cost::default());
    open(&app);
    wait("rebuilt texture device publishes full chain", || {
        coherent(&client, SOURCE, 0).is_some()
    });
    idle_slot(&app, &hub, "rebuild completion");
    assert_ne!(app.device_generation(), old_device);
    let new_generation = client
        .cooked_texture_info(SOURCE, ASSET, 0)
        .unwrap()
        .device_generation;
    assert_ne!(new_generation, old_generation);
    assert_device(&client.texture_stats().unwrap(), mode);
    equal_pixels(
        "rebuilt full",
        &wait_pixels(&app, "rebuilt pixels"),
        &full_reference,
    );
    quiet(&app, &client, &hub, &reads, "rebuilt");

    let manifest = pack.entry(ASSET.manifest_key()).unwrap();
    let short_id = SourceId {
        version: SOURCE.version + 1,
        ..SOURCE
    };
    let (mut short, short_reads) = ObservedSource::new(file.source(short_id));
    short.short_at(manifest.offset);
    hub.open(Arc::new(short), PackLimits::default()).unwrap();
    let before_short = status().presented;
    app.load(short_id);
    let mut error = None;
    wait("short manifest read is reported to the client", || {
        error = client.poll_error();
        error.is_some()
    });
    let error = error.unwrap();
    println!("short manifest rejection: {error:?}");
    assert!(error.contains("short pack read: unexpected end of file"));
    let header = Read::complete(0, 64);
    let index = Read::complete(64, pack.entries().len() as u64 * 80);
    assert_eq!(
        short_reads.snapshot(),
        [
            header,
            index,
            Read {
                offset: manifest.offset,
                bytes: manifest.stored,
                supplied: manifest.stored - 1
            },
        ]
    );
    assert_eq!(hub.stats().unknown_reads, 1);
    assert!(client.cooked_texture_info(short_id, ASSET, 0).is_none());
    quiet(&app, &client, &hub, &short_reads, "short read rejected");
    assert_eq!(status().presented, before_short);

    let before_unload = status().presented;
    app.unload(SOURCE);
    wait("unloaded image and geometry retire", || {
        client.cooked_texture_info(SOURCE, ASSET, 0).is_none()
            && client.stats().nodes_drawn == 0
            && status().presented > before_unload
            && replacement.used() == Cost::default()
    });
    assert_eq!(client.texture_stats().unwrap().retained_cpu_bytes, 0);
    assert_eq!(
        wait_pixels(&app, "unloaded scene pixels"),
        full_reference[..4].repeat((SIDE * SIDE) as usize)
    );
    // A second refused frame exceeds a zero deferred-write cap. Recovery must
    // recreate logical state while keeping the same physical device and ledger.
    app.set_deferred_limit(0);
    let after_unload = client.texture_stats().unwrap();
    let reset_gate = app.hold_staged(after_unload.staged_bytes);
    app.load(SOURCE);
    let (reset_frame, reset_stats) = reset_gate
        .entered
        .recv_timeout(BOUND)
        .expect("reloaded tail staged");
    assert_eq!(reset_frame.held_frames, 1);
    assert_eq!(reset_frame.quarantined_frames, 0);
    assert!(reset_frame.device.staging > 0);
    assert_eq!(reset_stats.flushed_bytes, after_unload.flushed_bytes);
    let before_reset = diagnostics().unwrap();
    let physical_before_reset = app.device_generation();
    let presented_before_reset = status().presented;
    close(CloseReason::Resign);
    app_phase(Phase::Background);
    reset_gate.release();
    let mut reset_error = None;
    wait(
        "the refused frame resets deferred uploads and releases its staging",
        || {
            if reset_error.is_none() {
                reset_error = client.poll_error();
            }
            diagnostics().unwrap().closed_out > before_reset.closed_out
                && reset_error.is_some()
                && replacement.used() == Cost::default()
        },
    );
    assert_eq!(
        reset_error.as_deref(),
        Some("more than 0 bytes of dropped frames: the scene is uploaded again")
    );
    assert_eq!(client.stats().deferred_bytes, 0);
    assert_eq!(status().presented, presented_before_reset);
    assert_eq!(
        diagnostics().unwrap().ledger.committed,
        before_reset.ledger.committed
    );
    assert!(client.cooked_texture_info(SOURCE, ASSET, 0).is_none());
    assert_eq!(app.device_generation(), physical_before_reset);
    app_phase(Phase::Active);
    open(&app);
    wait("same-device reset rebuilds visible cooked chains", || {
        coherent(&client, SOURCE, 0).is_some()
    });
    idle_slot(&app, &hub, "reset replay completion");
    assert_eq!(app.device_generation(), physical_before_reset);
    assert_ne!(
        client
            .cooked_texture_info(SOURCE, ASSET, 0)
            .unwrap()
            .device_generation,
        new_generation
    );
    assert_device(&client.texture_stats().unwrap(), mode);
    equal_pixels(
        "deferred-ceiling reset",
        &wait_pixels(&app, "reset pixels"),
        &full_reference,
    );
    quiet(&app, &client, &hub, &reads, "reset");

    let late_id = SourceId {
        version: SOURCE.version + 2,
        ..SOURCE
    };
    let (mut late, late_reads) = ObservedSource::new(file.source(late_id));
    let delayed = late.gate(vec![manifest.offset]);
    hub.open(Arc::new(late), PackLimits::default()).unwrap();
    app.load(late_id);
    assert_eq!(
        delayed.entered.recv_timeout(BOUND).unwrap(),
        (manifest.offset, manifest.stored)
    );
    let (preflush, postflush) = app.hold_upload();
    let before = status().presented;
    request_frame();
    let (flight, _) = preflush
        .entered
        .recv_timeout(BOUND)
        .expect("admitted live frame");
    assert_eq!(flight.held_frames, 1);
    assert_eq!(flight.quarantined_frames, 0);
    assert!(replacement.used().gpu > 0);
    preflush.release();
    let (flushed, _) = postflush
        .entered
        .recv_timeout(BOUND)
        .expect("flushed live frame");
    assert_eq!(flushed.held_frames, 1);
    // Flushed records count as unproven until the observer verifies the submit.
    assert_eq!(flushed.quarantined_frames, 1);
    assert_eq!(status().presented, before);
    close(CloseReason::Background);
    app_phase(Phase::Background);
    app.unregister();
    postflush.release();
    wait("painter drops while host owns last frame", || {
        app.is_dropped()
            && status().presented == before + 1
            && diagnostics().unwrap().frames_in_flight == 1
    });
    assert!(
        replacement.used().gpu > 0,
        "draw uses remain charged during background"
    );
    delayed.release.send(()).unwrap();
    wait("late read finished after painter removal", || {
        late_reads
            .snapshot()
            .contains(&Read::complete(manifest.offset, manifest.stored))
            && hub.stats().jobs == 0
    });
    assert_eq!(
        late_reads.snapshot(),
        [
            header,
            index,
            Read::complete(manifest.offset, manifest.stored)
        ]
    );
    assert_eq!(hub.stats().unknown_reads, 1);
    quiet(&app, &client, &hub, &late_reads, "background completion");
    assert!(replacement.used().gpu > 0);
    app_phase(Phase::Inactive);
    wait("observed last draw releases the device ledger", || {
        replacement.used() == Cost::default()
    });
    equal_pixels(
        "last submitted draw",
        &wait_pixels(&app, "retired frame pixels"),
        &full_reference,
    );
    app.retire();
    drop(app);
    for source in [SOURCE, short_id, late_id] {
        assert!(hub.forget_source(source).unwrap());
    }
    hub.close();
    drop(hub);
    wait("both ledgers release all charges", || {
        global.used() == Cost::default()
    });
    let d = diagnostics().unwrap();
    assert_eq!(d.halt, Halt::None);
    assert_eq!(d.ledger.commits_after_close, 0);
    assert_eq!(d.ledger.commits_outside_sections, 0);
    assert_eq!(d.ledger.created_after_close, 0);
    assert_eq!(d.ledger.errored, 0);
    assert_eq!(d.ledger.missing, None);
    assert_eq!(d.ledger.completed, d.ledger.committed);
    assert_eq!(d.frames_in_flight, 0);
    assert_eq!(d.device_losses, 1);
    assert!(client.poll_error().is_none());
    println!(
        "Metal {mode:?}: {} presents, {} commitments, no lifecycle violations; old device peak {:?}; new device peak {:?}; global peak {:?}",
        status().presented,
        d.ledger.committed,
        device.peak(),
        replacement.peak(),
        global.peak()
    );
}
