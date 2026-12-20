//! Verify the real desktop host against a separate preloaded Renderer.

#[path = "../examples/cooked_streaming/fixture.rs"]
mod fixture;
#[path = "../examples/cooked_streaming/playback.rs"]
mod playback;
#[path = "stream_texture_demand/reference.rs"]
mod reference;
#[path = "../examples/cooked_streaming/trace.rs"]
mod trace;

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use engine_render::streaming::ktx2;
use engine_render::streaming::manifest::{AssetManifest, Limits};
use engine_render::streaming::texture::{Rejection, TextureLimits};
use engine_render::streaming::{
    MemorySource, Pack, PackError, PackLimits, PackWriter, StreamError,
};
use engine_render::{GpuError, RenderError, wgpu::Features};

use playback::{CameraPath, Player};
use trace::ObservedSource;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

struct FixturePack(PathBuf);

impl FixturePack {
    fn new() -> Self {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let path = std::env::temp_dir().join(format!(
            "w3d-r7-playback-{}-{}.pack",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fixture::write_pack(&path).unwrap();
        Self(path)
    }
}

impl Drop for FixturePack {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn gpu_player(player: Result<Player>) -> Option<Player> {
    match player {
        Ok(player) => Some(player),
        Err(error) => {
            if matches!(
                error.downcast_ref::<RenderError>(),
                Some(RenderError::Gpu(
                    GpuError::NoAdapter(_) | GpuError::RequestDevice(_)
                ))
            ) && std::env::var("W3D_REQUIRE_GPU").as_deref() != Ok("1")
            {
                eprintln!("no GPU for the desktop cooked playback check: {error}");
                return None;
            }
            panic!("{error}");
        }
    }
}

#[test]
fn camera_driven_native_and_raw_pixels_match_independent_preloaded_chains() {
    let file = FixturePack::new();
    let bytes: Arc<[u8]> = std::fs::read(&file.0).unwrap().into();
    let source = MemorySource::new(fixture::SOURCE, bytes);
    let pack = Pack::open(Arc::new(source.clone()), PackLimits::default()).unwrap();
    let manifest = AssetManifest::read(&pack, fixture::ASSET, Limits::default()).unwrap();

    for (wanted, choice, expected) in [
        (Features::empty(), 3, 95_680),
        (Features::TEXTURE_COMPRESSION_ASTC, 0, 17_552),
        (Features::TEXTURE_COMPRESSION_BC, 1, 24_880),
        (Features::TEXTURE_COMPRESSION_ETC2, 2, 17_416),
    ] {
        let (observed, log) = ObservedSource::new(source.clone());
        let Some(mut player) = gpu_player(Player::new(
            Arc::new(observed),
            log.clone(),
            fixture::ASSET,
            wanted,
        )) else {
            return;
        };

        if !player.engine.device().features().contains(wanted) {
            eprintln!(
                "{wanted:?} unavailable on {:?}",
                player.engine.context().adapter_info()
            );
            player.unload().unwrap();
            continue;
        }
        player.frame_view(16.0);
        player.drain("tail-reference").unwrap();
        compare(&player, &pack, &manifest, wanted, choice, 2);

        let tail = player.engine.texture_stats().unwrap();
        assert_eq!(tail.fresh_mip_bytes, expected);
        assert_eq!(tail.staged_bytes, expected);
        assert_eq!(tail.flushed_bytes, expected);
        assert_eq!(tail.submitted_bytes, expected);
        for variants in &manifest.textures {
            for variant in variants.candidates() {
                for mip in 0..2 {
                    let entry = pack.entry(variant.key.mip_key(mip)).unwrap();
                    assert!(
                        log.snapshot()
                            .iter()
                            .all(|read| read.range.start != entry.offset)
                    );
                }
            }
        }

        player.replay(CameraPath::Camera, false).unwrap();
        compare(&player, &pack, &manifest, wanted, choice, 0);
        player.idle("detail-reference").unwrap();
        let settled = player.capture("detail-reference").unwrap();
        // A second fixed near view settles without another source read.
        let before = log.snapshot().len();
        player.replay(CameraPath::Fixed, true).unwrap();
        assert_eq!(log.snapshot().len(), before);
        assert_eq!(player.capture("fixed-reference").unwrap(), settled);
        player.unload().unwrap();
    }
}

fn compare(
    player: &Player,
    pack: &Pack,
    manifest: &AssetManifest,
    wanted: Features,
    choice: usize,
    base: u32,
) {
    let residents = player.residents();
    assert_eq!(residents.len(), 5);
    for (info, texture) in residents.iter().zip(&manifest.textures) {
        let image = info.image.as_ref().unwrap();
        let expected = texture.candidates().nth(choice).unwrap();
        assert_eq!(image.variant, expected.key);
        assert_eq!(image.source_base, base);
        assert_eq!(image.extent, [240 >> base; 2]);
        assert_eq!(image.mip_count, 8 - base);
        assert!(image.visible_use);
    }
    let streamed = player.capture("streamed-reference").unwrap();
    let preloaded = reference::draw(&player.engine, pack, manifest, choice, base);
    assert_eq!(
        (streamed.width, streamed.height),
        (preloaded.width, preloaded.height)
    );
    // Exercise the same material with a fresh host that starts with the complete
    // selected interval prescribed by its manifest. It never visits a different
    // residency on the way to this comparison.
    let fixed = fixed_pack(pack, manifest.clone(), choice, base);
    let (source, log) = ObservedSource::new(fixed);
    let mut direct = Player::new(Arc::new(source), log, fixture::ASSET, wanted).unwrap();
    direct.frame_view(if base == 2 { 16.0 } else { 1.0 });
    direct.drain("same-path-reference").unwrap();
    for (fixed, streamed) in direct.residents().iter().zip(&residents) {
        let fixed = fixed.image.as_ref().unwrap();
        let streamed = streamed.image.as_ref().unwrap();
        assert_eq!(fixed.variant, streamed.variant);
        assert_eq!(fixed.source_base, streamed.source_base);
        assert_eq!(fixed.last_level, streamed.last_level);
        assert_eq!(fixed.encoding, streamed.encoding);
    }
    assert!(
        direct.capture("same-path-reference").unwrap() == streamed,
        "same path must be bit exact"
    );
    direct.unload().unwrap();

    let (mut alpha_mismatches, mut histogram) = (0, [0; 256]);
    for (actual, expected) in streamed
        .pixels
        .as_chunks::<4>()
        .0
        .iter()
        .zip(preloaded.pixels.as_chunks::<4>().0.iter())
    {
        for channel in 0..3 {
            histogram[actual[channel].abs_diff(expected[channel]) as usize] += 1;
        }
        alpha_mismatches += usize::from(actual[3] != expected[3]);
    }
    let maximum = histogram.iter().rposition(|&count| count != 0).unwrap();
    eprintln!(
        "independent PBR choice {choice} base {base}: alpha mismatches {alpha_mismatches}, RGB absolute error counts {:?}",
        &histogram[..=maximum]
    );
    assert_eq!(alpha_mismatches, 0);
    // The reference has a separate shader layout and compiler lowering.
    assert!(maximum <= 1);
}

fn fixed_pack(pack: &Pack, mut manifest: AssetManifest, choice: usize, base: u32) -> MemorySource {
    let limits = Limits::default();
    let geometry = manifest
        .geometry
        .unwrap()
        .read(pack, manifest.key, limits)
        .unwrap();
    let (_, geometry) = geometry.encode_page(manifest.key, limits).unwrap();
    let mut blobs = Vec::new();
    for texture in &mut manifest.textures {
        if choice == 3 {
            texture.preferred.clear();
        } else {
            texture.preferred = vec![texture.preferred[choice]];
        }
        for variant in texture
            .preferred
            .iter_mut()
            .chain(std::iter::once(&mut texture.fallback))
        {
            variant.tail_base = base;
            let levels: Vec<_> = (0..8)
                .map(|mip| {
                    let entry = pack.entry(variant.key.mip_key(mip)).unwrap();
                    let mut bytes = vec![0; entry.stored as usize];
                    pack.read_into(entry.key, &mut bytes).unwrap();
                    bytes
                })
                .collect();
            let bytes: Vec<_> = levels.iter().map(Vec::as_slice).collect();
            let format = variant.encoding.validate_native().unwrap().format;
            let [width, height] = variant.base_dimensions;
            let ktx_limits = ktx2::Limits::default();
            let blob = ktx2::write(format, width, height, &bytes, ktx_limits).unwrap();
            variant.blob_len = blob.len() as u64;
            let pages = ktx2::File::parse(&blob, ktx_limits)
                .unwrap()
                .pack_pages(variant.key)
                .unwrap();
            blobs.push((blob, pages));
        }
    }
    let manifest = manifest.encode_page(limits).unwrap();
    let mut writer = PackWriter::new(PackLimits::default());
    manifest.push_to(&mut writer).unwrap();
    geometry.push_to(&mut writer).unwrap();
    for (blob, pages) in &blobs {
        writer.push_blob(blob, pages).unwrap();
    }
    let file = FixturePack(std::env::temp_dir().join(format!(
        "w3d-r7-fixed-{}-{choice}-{base}.pack",
        std::process::id()
    )));
    writer.finish(&file.0).unwrap();
    MemorySource::new(fixture::SOURCE, std::fs::read(&file.0).unwrap().into())
}

#[test]
fn corrupt_hd_and_impossible_chain_budget_keep_visible_usable_residency() {
    let file = FixturePack::new();
    let payload = std::fs::read(&file.0).unwrap();
    let original = MemorySource::new(fixture::SOURCE, payload.clone().into());
    let pack = Pack::open(Arc::new(original), PackLimits::default()).unwrap();
    let broken = fixture::ASSET.variant(4).mip_key(0);
    let offset = pack.entry(broken).unwrap().offset;

    for max_chain_bytes in [None, Some(20_000)] {
        let source = if max_chain_bytes.is_none() {
            let mut mutated = payload.clone();
            mutated[offset as usize] ^= 0x01;
            MemorySource::new(fixture::SOURCE, mutated.into())
        } else {
            MemorySource::new(fixture::SOURCE, payload.clone().into())
        };
        let mut limits = TextureLimits::default();
        if let Some(bytes) = max_chain_bytes {
            limits.max_chain_bytes = bytes;
        }
        let (observed, log) = ObservedSource::new(source);
        let Some(mut player) = gpu_player(Player::with_limits(
            Arc::new(observed),
            log.clone(),
            fixture::ASSET,
            Features::empty(),
            limits,
        )) else {
            return;
        };
        player.frame_view(16.0);
        player.drain("failure-test-tail").unwrap();
        let tail = player.engine.texture_stats().unwrap();
        player.frame_view(1.0);
        player.drain("failure-test-detail").unwrap();
        let residents = player.residents();
        let image = residents[0].image.as_ref().unwrap();
        let fault = residents[0].last_failure.as_ref().unwrap();
        let texture_stats = player.engine.texture_stats().unwrap();
        assert!(image.visible_use);
        assert_eq!(image.variant.variant, 4);
        assert_eq!(residents[0].requested_base, Some(0));
        let reads = log.snapshot();
        if max_chain_bytes.is_some() {
            assert!(matches!(fault.reason, Rejection::TooLarge("texture chain")));
            assert_eq!(image.source_base, 2);
            assert_eq!(texture_stats.submitted_bytes, tail.submitted_bytes);
            assert!(reads.iter().all(|read| read.range.start != offset));
        } else {
            assert!(
                matches!(&fault.reason, Rejection::Page(StreamError::Pack(error)) if matches!(error.as_ref(), PackError::PayloadChecksum(key) if *key == broken))
            );
            assert_eq!(fault.level, Some(0));
            assert_eq!(image.source_base, 1);
            assert!(residents[1..].iter().all(|info| {
                info.image
                    .as_ref()
                    .is_some_and(|resident| resident.visible_use && resident.source_base == 0)
            }));
            assert_eq!(
                reads
                    .iter()
                    .filter(|read| read.range.start == offset)
                    .count(),
                1
            );
        }
        player.idle("failure-test").unwrap();
        player.capture("failure-test").unwrap();
        player.unload().unwrap();
    }
}

#[test]
fn on_demand_paces_coverage_without_additional_reads_or_submissions() {
    use engine_core::glam::Mat4;
    use engine_render::streaming::FileSource;
    use engine_render::{FrameOutcome, InstanceTransform};
    use std::time::{Duration, Instant};

    let path = FixturePack::new();
    let (source, log) = ObservedSource::new(FileSource::open(fixture::SOURCE, &path.0).unwrap());
    let mut limits = engine_render::streaming::texture::TextureLimits::default();
    limits.max_view_samples = 1;
    let Some(mut player) = gpu_player(Player::with_limits(
        Arc::new(source),
        log.clone(),
        fixture::ASSET,
        Features::empty(),
        limits,
    )) else {
        return;
    };
    let nodes = player
        .engine
        .scene()
        .nodes()
        .map(|(node, _)| node)
        .collect::<Vec<_>>();
    for &node in &nodes[1..] {
        player
            .engine
            .scene_mut()
            .set_node_visible(node, false)
            .unwrap();
    }
    player.frame_view(64.0);
    player.drain("on-demand-far-tail").unwrap();
    let reads = log.snapshot().len();
    let submissions = player.engine.submissions();
    let start = Instant::now();
    player
        .engine
        .scene_mut()
        .set_node_instances(
            nodes[0],
            Some(vec![InstanceTransform::new(Mat4::IDENTITY); 1_000]),
        )
        .unwrap();
    assert!(matches!(
        player
            .engine
            .render_frame(player.started.elapsed())
            .unwrap(),
        FrameOutcome::Rendered(_)
    ));
    let mut immediate = 0;
    let mut delayed = 0;
    let mut calls = 0;
    loop {
        calls += 1;
        let report = player.engine.service_streaming(8, 16 << 20);
        assert!(!report.changed);
        match player.engine.streaming_service_delay() {
            Some(Duration::ZERO) => immediate += 1,
            Some(delay) => {
                assert_eq!(delay, Duration::from_millis(2));
                delayed += 1;
                std::thread::sleep(delay);
            }
            None => break,
        }
        assert!(start.elapsed() < Duration::from_secs(5));
    }
    println!(
        "on-demand1000 calls={calls} immediate={immediate} delayed={delayed} elapsed_us={}",
        start.elapsed().as_micros()
    );
    assert_eq!(calls, 1_002);
    assert_eq!(delayed, 31);
    assert_eq!(immediate, 970);
    assert_eq!(log.snapshot().len(), reads);
    assert_eq!(player.engine.submissions() - submissions, 1);
    player.idle("on-demand-distant-repeats").unwrap();
}
