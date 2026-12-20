//! Real cooked visibility fallback at an unsafe perspective denominator.

#[path = "../examples/visibility_streaming/fixture.rs"]
mod fixture;

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use engine_render::prelude::*;
use engine_render::streaming::manifest::AssetKey;
use engine_render::streaming::session::{SessionLimits, StreamSession};
use engine_render::streaming::texture::TextureLimits;
use engine_render::streaming::{
    Budget, Cost, FileSource, PackLimits, SourceId, SourceStatus, StreamHub, StreamLimits,
};
use engine_render::visibility::{VisibilityMode, VisibilityReason};
use engine_render::{GpuConfig, GpuError, wgpu};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const SIZE: u32 = 96;
const SOURCE: SourceId = SourceId {
    namespace: 0x523130,
    version: 1,
};
const ASSET: AssetKey = AssetKey {
    asset: 0x5239,
    revision: 17,
};

struct TempPack(PathBuf);

impl TempPack {
    fn new() -> Self {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "w3d-visibility-projection-{}-{now}.pack",
            std::process::id(),
        ));
        fixture::write(&path).unwrap();
        Self(path)
    }
}

impl Drop for TempPack {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn budget() -> Budget {
    Budget::new(Cost {
        cpu: 128 << 20,
        gpu: 128 << 20,
        staging: 32 << 20,
        slots: 1024,
    })
}

#[test]
fn extreme_positive_clip_w_falls_back_to_exact_forward_pixels() {
    let gpu = GpuConfig {
        backends: if cfg!(target_os = "macos") {
            wgpu::Backends::METAL
        } else {
            wgpu::Backends::PRIMARY
        },
        ..GpuConfig::default()
    };
    let config = EngineConfig {
        headless_size: (SIZE, SIZE),
        render: RenderSettings {
            sample_count: 1,
            ..RenderSettings::default()
        },
        ..EngineConfig::default()
    };
    let mut engine = match Engine::new_headless(&gpu, config) {
        Ok(engine) => engine,
        Err(RenderError::Gpu(GpuError::NoAdapter(_) | GpuError::RequestDevice(_)))
            if std::env::var("W3D_REQUIRE_GPU").as_deref() != Ok("1") =>
        {
            eprintln!("no GPU for visibility projection");
            return;
        }
        Err(error) => panic!("required real GPU: {error}"),
    };
    let pack = TempPack::new();
    let hub = StreamHub::new(budget(), StreamLimits::default()).unwrap();
    let owner = std::thread::current();
    let consumer = hub.subscribe(Arc::new(move || owner.unpark())).unwrap();
    engine
        .attach_streaming(StreamSession::new(consumer, budget(), SessionLimits::default()).unwrap())
        .unwrap();
    engine.enable_cooked(TextureLimits::default()).unwrap();
    engine
        .set_visibility_mode(VisibilityMode::Visibility)
        .unwrap();
    engine
        .scene_mut()
        .set_camera(Camera::orthographic(2.5, 0.1, 10.0).looking_at(
            Vec3::Z * 3.0,
            Vec3::ZERO,
            Vec3::Y,
        ));
    hub.open(
        Arc::new(FileSource::open(SOURCE, &pack.0).unwrap()),
        PackLimits::default(),
    )
    .unwrap();
    let deadline = Instant::now() + Duration::from_secs(5);
    let wait = |description| {
        assert!(
            Instant::now() < deadline,
            "timed out waiting for {description}"
        );
        std::thread::park_timeout(Duration::from_millis(1));
    };
    loop {
        match hub.source_status(SOURCE) {
            Some(SourceStatus::Ready) => break,
            Some(SourceStatus::Failed(error)) => panic!("{error}"),
            _ => wait("source"),
        }
    }
    let ticket = engine.request_cooked(SOURCE, ASSET).unwrap();
    let installed = loop {
        engine.service_streaming(64, 1 << 20);
        if let Some(instance) = engine.install_cooked(ticket).unwrap() {
            break instance;
        }
        wait("install");
    };
    loop {
        engine.render_to_image(SIZE, SIZE).unwrap();
        if engine
            .visibility_stats()
            .is_some_and(|stats| stats.effective == VisibilityMode::Visibility)
            && engine
                .resident_info(installed.textures()[0])
                .and_then(|info| info.image)
                .is_some_and(|image| image.visible_use && image.source_base == 0)
        {
            break;
        }
        wait("accepted visibility and full-resolution material");
    }
    assert_eq!(
        engine
            .geometry_info(installed.meshes()[0])
            .unwrap()
            .active_pages,
        2
    );
    let prior = engine
        .resident_info(installed.textures()[0])
        .unwrap()
        .image
        .unwrap();

    for (&node, x) in installed.nodes().iter().zip([-7e5, 7e5]) {
        let transform =
            Mat4::from_translation(Vec3::new(x, 0.0, -4e12)) * Mat4::from_scale(Vec3::splat(1e6));
        engine
            .scene_mut()
            .set_node_transform(node.handle(), transform)
            .unwrap();
    }
    engine
        .scene_mut()
        .set_camera(Camera::perspective(1e-6, 2e12, 8e12));
    let requested = engine.render_to_image(SIZE, SIZE).unwrap();
    let stats = engine.visibility_stats().unwrap();
    let sentinel = requested
        .pixels
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|pixel| **pixel == [255, 0, 255, 255])
        .count();
    println!("extreme perspective stats {stats:?}, fault pixels {sentinel}");

    engine.set_visibility_mode(VisibilityMode::Forward).unwrap();
    let forward = engine.render_to_image(SIZE, SIZE).unwrap();
    let same_image = engine
        .resident_info(installed.textures()[0])
        .unwrap()
        .image
        .unwrap();
    assert_eq!(
        (same_image.allocation, same_image.view_epoch),
        (prior.allocation, prior.view_epoch)
    );
    let pixels = forward.pixels.as_chunks::<4>().0;
    let background = pixels[0];
    assert!(pixels.iter().filter(|pixel| **pixel != background).count() > 256);
    assert_eq!(
        (stats.effective, stats.reason),
        (VisibilityMode::Forward, VisibilityReason::Degenerate)
    );
    assert_eq!((stats.attachment_bytes, stats.upload_bytes), (0, 0));
    assert_eq!(sentinel, 0);
    assert_eq!(requested.pixels, forward.pixels);
}
