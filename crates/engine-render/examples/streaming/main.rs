//! Streams a material's colour from two pages of a local pack and checks real pixels.

mod scene;

use std::error::Error;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use engine_render::prelude::*;
use engine_render::streaming::{
    Budget, FileSource, MemorySource, Source, SourceId, StreamHub,
    session::{SessionLimits, StreamSession},
};
use engine_render::{FrameOutcome, SkipReason};
use scene::{DETAIL, FALLBACK, PAGE_SIZE, ROOT, SOURCE, center, page};

type DemoResult<T> = Result<T, Box<dyn Error>>;

struct TempPack(PathBuf);

impl TempPack {
    fn create() -> DemoResult<Self> {
        let root =
            std::env::var_os("CARGO_TARGET_DIR").map_or_else(std::env::temp_dir, PathBuf::from);
        let directory = root.join(format!("w3d-stream-{}", std::process::id()));
        std::fs::create_dir(&directory)?;
        Ok(Self(directory))
    }

    fn path(&self) -> PathBuf {
        self.0.join("colors.w3d")
    }
}

impl Drop for TempPack {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(self.path());
        let _ = std::fs::remove_dir(&self.0);
    }
}

struct TracedSource {
    backing: Box<dyn Source>,
    reads: Mutex<Vec<(u64, usize)>>,
}

impl Source for TracedSource {
    fn id(&self) -> SourceId {
        self.backing.id()
    }

    fn len(&self) -> u64 {
        self.backing.len()
    }

    fn external_bytes(&self) -> u64 {
        self.backing.external_bytes()
    }

    fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> io::Result<()> {
        self.backing.read_exact_at(offset, dst)?;
        self.reads
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .push((offset, dst.len()));
        Ok(())
    }
}

struct SlowSource(Arc<[u8]>);

impl Source for SlowSource {
    fn id(&self) -> SourceId {
        SOURCE
    }

    fn len(&self) -> u64 {
        self.0.len() as u64
    }

    fn external_bytes(&self) -> u64 {
        self.len()
    }

    fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> io::Result<()> {
        std::thread::sleep(Duration::from_millis(2));
        let start = usize::try_from(offset).map_err(|_| io::ErrorKind::UnexpectedEof)?;
        let bytes = start
            .checked_add(dst.len())
            .and_then(|end| self.0.get(start..end))
            .ok_or(io::ErrorKind::UnexpectedEof)?;
        dst.copy_from_slice(bytes);
        Ok(())
    }
}

fn source(kind: &str, path: &Path) -> DemoResult<Arc<TracedSource>> {
    let backing: Box<dyn Source> = match kind {
        "memory" => Box::new(MemorySource::new(SOURCE, std::fs::read(path)?.into())),
        "file" => Box::new(FileSource::open(SOURCE, path)?),
        "custom" => Box::new(SlowSource(std::fs::read(path)?.into())),
        _ => {
            return Err(format!("unknown source {kind:?}; use memory, file, custom or all").into());
        }
    };
    Ok(Arc::new(TracedSource {
        backing,
        reads: Mutex::new(Vec::new()),
    }))
}

fn submitted(engine: &mut Engine, start: Instant) -> DemoResult<RenderStats> {
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        if let FrameOutcome::Rendered(stats) = engine.render_frame(start.elapsed())? {
            return Ok(stats);
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err("stream update timed out".into());
        }
        std::thread::park_timeout(
            engine
                .streaming_service_delay()
                .map_or(remaining, |delay| delay.min(remaining)),
        );
    }
}

fn expect_pixel(engine: &Engine, expected: [u8; 4]) -> DemoResult<[u8; 4]> {
    let pixel = center(&engine.read_headless_pixels()?)?;
    if pixel != expected {
        return Err(format!("center pixel {pixel:?}, expected {expected:?}").into());
    }
    Ok(pixel)
}

fn play(kind: &str, path: &Path) -> DemoResult<()> {
    let source = source(kind, path)?;
    let global = Budget::new(scene::limits());
    let device = Budget::new(scene::limits());
    let hub = StreamHub::new(global.clone(), scene::stream_limits())?;
    let thread = std::thread::current();
    let consumer = hub.subscribe(Arc::new(move || thread.unpark()))?;
    let mut engine = Engine::new_headless(
        &GpuConfig::default(),
        EngineConfig {
            headless_size: (65, 17),
            ..EngineConfig::default()
        },
    )?;
    let buffer = scene::install(&mut engine)?;
    let buffer = engine.scene().scoped(buffer);
    engine.attach_streaming(StreamSession::new(
        consumer,
        device.clone(),
        SessionLimits::default(),
    )?)?;
    hub.open(source.clone(), scene::pack_limits())?;

    let start = Instant::now();
    submitted(&mut engine, start)?;
    let fallback = expect_pixel(&engine, FALLBACK)?;
    engine.request_frame();
    let baseline = submitted(&mut engine, start)?.upload_bytes;

    engine.bind_stream_buffer(buffer, page(0))?;
    let root_upload = submitted(&mut engine, start)?.upload_bytes;
    let root = expect_pixel(&engine, ROOT)?;
    engine.bind_stream_buffer(buffer, page(1))?;
    let detail_upload = submitted(&mut engine, start)?.upload_bytes;
    let detail = expect_pixel(&engine, DETAIL)?;
    if engine.trim_streaming(0) != PAGE_SIZE {
        return Err("trim did not evict the complete buffer".into());
    }
    submitted(&mut engine, start)?;
    let trimmed = expect_pixel(&engine, FALLBACK)?;
    hub.trim(0);
    engine.bind_stream_buffer(buffer, page(0))?;
    let reload_upload = submitted(&mut engine, start)?.upload_bytes;
    let reloaded = expect_pixel(&engine, ROOT)?;

    let uploads =
        [root_upload, detail_upload, reload_upload].map(|total| total.checked_sub(baseline));
    if uploads != [Some(PAGE_SIZE); 3] {
        return Err(
            format!("unexpected upload-byte deltas {uploads:?} (baseline {baseline})").into(),
        );
    }
    let count = engine.submissions();
    for _ in 0..8 {
        if !matches!(
            engine.render_frame(start.elapsed())?,
            FrameOutcome::Skipped(SkipReason::Idle)
        ) {
            return Err("settled OnDemand engine submitted another frame".into());
        }
    }
    let reads = source
        .reads
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .clone();
    let expected_ranges = [(0, 64), (64, 160), (224, 16), (240, 16), (224, 16)];
    let stats = hub.stats();
    if reads != expected_ranges || stats.read_bytes != 272 {
        return Err(format!(
            "unexpected source reads {reads:?}, total {}",
            stats.read_bytes
        )
        .into());
    }

    let gpu = engine.context().adapter_info();
    println!("{kind} on {} ({:?})", gpu.name, gpu.backend);
    println!(
        "  center RGBA fallback={fallback:?} root={root:?} detail={detail:?} trim={trimmed:?} reload={reloaded:?}"
    );
    println!(
        "  read (offset, bytes)={reads:?}, successful_bytes={}",
        stats.read_bytes
    );
    println!(
        "  GPU streamed upload bytes (same-frame baseline subtracted)={:?}, total=48",
        [PAGE_SIZE; 3]
    );
    println!(
        "  global peak={:?}; device peak={:?}",
        global.peak(),
        device.peak()
    );
    println!(
        "  additional OnDemand submissions after settling={}",
        engine.submissions() - count
    );
    Ok(())
}

fn main() -> DemoResult<()> {
    let mode = std::env::args().nth(1);
    let mode = mode.as_deref().unwrap_or("all");
    let kinds: &[&str] = if mode == "all" {
        &["memory", "file", "custom"]
    } else {
        &[mode]
    };
    let temp = TempPack::create()?;
    let path = temp.path();
    scene::write_pack(&path)?;
    for kind in kinds {
        play(kind, &path)?;
    }
    Ok(())
}
