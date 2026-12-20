#![cfg(test)]

mod keep_tail_tests;
mod recovery;
use std::collections::BTreeMap;
use std::io;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::time::{Duration, Instant};

use crate::streaming::codec::{Decode, Sampling, TextureEncoding, TextureFormat};
use crate::streaming::ktx2::{self, TextureVariantKey};
use crate::streaming::manifest::{
    CookedTexture, GpuCaps, SourcePrecision, TextureRole, TextureVariant, Transfer,
};
use crate::streaming::session::{
    Access, AspectMask, CompletionSource, ExecutionLane, Phase, ResourceRange, ResourceUse,
    Retirement, SessionLimits, Usage,
};
use crate::streaming::{
    Key, MemorySource, Pack, PackLimits, PackWriter, Source, StreamHub, StreamLimits,
};

use super::*;

const TEST_ASSET: AssetKey = AssetKey {
    asset: 510,
    revision: 17,
};
const TEST_SOURCE: SourceId = SourceId {
    namespace: 703,
    version: 1,
};
const CEILING: u64 = 64 * 1024;
const GPU_CAP: Cost = Cost {
    cpu: 0,
    gpu: 1 << 20,
    staging: 4 << 20,
    slots: 16,
};
const GLOBAL_CAP: Cost = Cost {
    cpu: 8 << 20,
    slots: 32,
    ..GPU_CAP
};
const PACK: PackLimits = PackLimits {
    max_entries: 96,
    max_dependencies: 0,
    max_directory_bytes: 8192,
    max_page_bytes: CEILING,
    max_decoded_bytes: 1 << 20,
    max_dependency_depth: 16,
};
const ASTC: wgpu::Features = wgpu::Features::TEXTURE_COMPRESSION_ASTC;
const TIMEOUT: Duration = Duration::from_secs(5);

/// Valid LDR void-extent ASTC solid color, varying red by mip.
const ASTC_BLOCK: [u8; 16] = [
    0xfc, 0xfd, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0, 0, 0x22, 0x22, 0x44, 0x44, 0xff, 0xff,
];

#[derive(Clone, Copy)]
enum Fault {
    None,
    BadPrefix,
    ShortMip(u32),
}

fn variant(
    id: u32,
    format: TextureFormat,
    dims: [u32; 2],
    tail_base: u32,
) -> (TextureVariant, Vec<u8>) {
    let count = u32::BITS - dims[0].max(dims[1]).leading_zeros();
    let mut mips = Vec::new();
    for level in 0..count {
        let [width, height] = dims.map(|size| (size >> level).max(1));
        let layout = format.block_layout(width, height).unwrap();
        let mut bytes = Vec::with_capacity(layout.bytes as usize);
        if format.is_compressed() {
            let mut block = ASTC_BLOCK;
            block[8] = level as u8;
            for _ in 0..layout.bytes / 16 {
                bytes.extend(block);
            }
        } else {
            for _ in 0..layout.bytes / 4 {
                bytes.extend([level as u8, 0x22, 0x44, 0xff]);
            }
        }
        mips.push(bytes);
    }
    let slices: Vec<_> = mips.iter().map(Vec::as_slice).collect();
    let blob = ktx2::write(format, dims[0], dims[1], &slices, ktx2::Limits::default()).unwrap();
    (
        TextureVariant {
            key: TEST_ASSET.variant(id),
            encoding: TextureEncoding::native(format, Decode::Direct, Sampling::Filtering),
            blob_len: blob.len() as u64,
            base_dimensions: dims,
            tail_base,
        },
        blob,
    )
}

fn logical(fallback: TextureVariant, preferred: Vec<TextureVariant>) -> CookedTexture {
    CookedTexture {
        name: None,
        role: TextureRole::BaseColor,
        transfer: Transfer::Srgb,
        source_precision: SourcePrecision::Unorm(8),
        source_dimensions: fallback.base_dimensions,
        target_dimensions: fallback.base_dimensions,
        has_alpha: true,
        alpha_cutoff: None,
        exact_height: false,
        signed_hdr: false,
        environment_sh: None,
        preferred,
        fallback,
    }
}

fn playback_pack(fault: Fault, second: bool) -> Arc<ProbeSource> {
    playback_pack_with_tail(fault, second.then_some(([4, 4], 2)))
}

fn playback_pack_with_tail(fault: Fault, second: Option<([u32; 2], u32)>) -> Arc<ProbeSource> {
    playback_pack_with_target(fault, second, [80; 2])
}

fn playback_pack_with_target(
    fault: Fault,
    second: Option<([u32; 2], u32)>,
    target: [u32; 2],
) -> Arc<ProbeSource> {
    let limits = manifest::Limits::default();
    // All declared ASTC 5x5 bases are aligned. At 5x5 the tail also contains
    // logical 2x2 and 1x1 sub-block mips, neither a separate physical base.
    let (preferred, mut preferred_blob) = variant(0, TextureFormat::Astc5x5UnormSrgb, [80, 80], 4);
    let (fallback, raw) = variant(1, TextureFormat::Rgba8UnormSrgb, [80, 80], 4);
    let (small_dimensions, small_base) = second.unwrap_or(([4, 4], 2));
    let (small, small_raw) = variant(
        2,
        TextureFormat::Rgba8UnormSrgb,
        small_dimensions,
        small_base,
    );
    let mut unknown = preferred;
    unknown.key = TEST_ASSET.variant(99);
    unknown.encoding.codec = 81;
    let mut large = logical(fallback, vec![unknown, preferred]);
    large.source_dimensions = target;
    large.target_dimensions = target;
    let mut textures = vec![large];
    if second.is_some() {
        textures.push(logical(small, Vec::new()));
    }
    let manifest = AssetManifest {
        key: TEST_ASSET,
        geometry: None,
        materials: Vec::new(),
        textures,
    };
    let page = manifest.encode_page(limits).unwrap();
    let specs = |blob: &[u8], key: TextureVariantKey| {
        let file = ktx2::File::parse(blob, limits.ktx2).unwrap();
        file.pack_pages(key).unwrap()
    };
    let preferred_pages = specs(&preferred_blob, preferred.key);
    let raw_pages = specs(&raw, fallback.key);
    let small_pages = specs(&small_raw, small.key);
    if matches!(fault, Fault::BadPrefix) {
        // Corrupt only the index signature, then let PackWriter authenticate
        // that actual byte sequence. The KTX parser, not R6 CRC, must fail.
        preferred_blob[0] ^= 0x20;
    }
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let path = std::env::temp_dir().join(format!(
        "w3d-d2-{}-{}.pack",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let mut writer = PackWriter::new(PACK);
    page.push_to(&mut writer).unwrap();
    writer.push_blob(&preferred_blob, &preferred_pages).unwrap();
    writer.push_blob(&raw, &raw_pages).unwrap();
    if second.is_some() {
        writer.push_blob(&small_raw, &small_pages).unwrap();
    }
    writer.finish(&path).unwrap();
    let bytes = std::fs::read(&path).unwrap();
    std::fs::remove_file(path).unwrap();
    let memory = MemorySource::new(TEST_SOURCE, bytes.into());
    let index = Pack::open(Arc::new(memory.clone()), PACK).unwrap();
    let entries: BTreeMap<u64, Key> = index
        .entries()
        .iter()
        .map(|entry| (entry.offset, entry.key))
        .collect();
    let fault = if let Fault::ShortMip(mip) = fault {
        Some(preferred.key.mip_key(mip))
    } else {
        None
    };
    Arc::new(ProbeSource {
        memory,
        entries,
        read: std::sync::Mutex::new(Vec::new()),
        gate: std::sync::Mutex::new(None),
        fault,
    })
}

struct ReadGate {
    key: Key,
    entered: mpsc::Sender<()>,
    release: Receiver<()>,
}

struct ProbeSource {
    memory: MemorySource,
    entries: BTreeMap<u64, Key>,
    read: std::sync::Mutex<Vec<Key>>,
    gate: std::sync::Mutex<Option<ReadGate>>,
    fault: Option<Key>,
}

impl Source for ProbeSource {
    fn id(&self) -> SourceId {
        TEST_SOURCE
    }
    fn len(&self) -> u64 {
        self.memory.len()
    }
    fn read_exact_at(&self, offset: u64, bytes: &mut [u8]) -> io::Result<()> {
        if let Some(&key) = self.entries.get(&offset) {
            self.read.lock().unwrap().push(key);
            let gate = self.gate.lock().unwrap().take_if(|gate| gate.key == key);
            if let Some(gate) = gate {
                gate.entered.send(()).map_err(io::Error::other)?;
                gate.release
                    .recv_timeout(TIMEOUT)
                    .map_err(io::Error::other)?;
            }
            if Some(key) == self.fault {
                return Err(io::ErrorKind::UnexpectedEof.into());
            }
        }
        self.memory.read_exact_at(offset, bytes)
    }
}

struct Harness {
    _hub: StreamHub,
    session: StreamSession,
    retirement: Retirement,
    runtime: TextureRuntime,
    wake: Receiver<()>,
    source: Arc<ProbeSource>,
    clock: u64,
}

impl Harness {
    fn new(source: Arc<ProbeSource>, enabled: wgpu::Features, device_cap: Cost) -> Self {
        let global = Budget::new(GLOBAL_CAP);
        let device = Budget::new(device_cap);
        let hub = StreamHub::new(
            global.clone(),
            StreamLimits {
                max_root_bytes: 4096,
                max_page_bytes: CEILING,
                max_cached_pages: 1,
                max_deliveries_per_consumer: 1,
                ..StreamLimits::default()
            },
        )
        .unwrap();
        let (send, wake) = mpsc::channel();
        let consumer = hub
            .subscribe(Arc::new(move || {
                let _ = send.send(());
            }))
            .unwrap();
        let mut session = StreamSession::new(
            consumer,
            device.clone(),
            SessionLimits {
                max_frames: 1,
                ..SessionLimits::default()
            },
        )
        .unwrap();
        let retirement = session.attach_host().unwrap();
        session.activate_device(8).unwrap();
        let limits = TextureLimits {
            max_candidates_per_frame: 1,
            ..TextureLimits::default()
        };
        let runtime = TextureRuntime::with_formats(
            session.owner(),
            8,
            (global, device),
            DeviceFormats::guaranteed(GpuCaps {
                adapter_features: ASTC,
                device_features: enabled,
                max_texture_dimension_2d: 4096,
            }),
            limits,
            CEILING,
        )
        .unwrap();
        hub.open(source.clone(), PACK).unwrap();
        Self {
            _hub: hub,
            session,
            retirement,
            runtime,
            wake,
            source,
            clock: 0,
        }
    }

    fn progress<T>(&mut self, mut check: impl FnMut(&mut Self) -> Option<T>) -> T {
        let deadline = Instant::now() + TIMEOUT;
        loop {
            if let Some(value) = check(self) {
                return value;
            }
            let report = self
                .session
                .service_with_pages(1, CEILING, &mut self.runtime);
            if !report.more && !self.runtime.runnable() {
                if let Some(value) = check(self) {
                    return value;
                }
                self.wake
                    .recv_timeout(deadline.saturating_duration_since(Instant::now()))
                    .unwrap();
            }
            assert!(Instant::now() < deadline, "cooked playback did not settle");
        }
    }

    fn install(&mut self) -> (Scene, CookedInstance) {
        let mut scene = Scene::new();
        let ticket = self
            .runtime
            .request_cooked(
                self.session.texture_consumer(),
                &scene,
                TEST_SOURCE,
                TEST_ASSET,
            )
            .unwrap();
        let asset = self.progress(|host| host.runtime.take_cooked(ticket).unwrap());
        let instance = scene.add_cooked(&asset).unwrap();
        self.runtime
            .bind_cooked(&self.session, &scene, &instance)
            .unwrap();
        (scene, instance)
    }

    fn peer(&mut self, scene: &mut Scene) -> CookedInstance {
        let ticket = self
            .runtime
            .request_cooked(
                self.session.texture_consumer(),
                scene,
                TEST_SOURCE,
                TEST_ASSET,
            )
            .unwrap();
        let asset = self.progress(|host| host.runtime.take_cooked(ticket).unwrap());
        let instance = scene.add_cooked(&asset).unwrap();
        self.runtime
            .bind_cooked(&self.session, scene, &instance)
            .unwrap();
        instance
    }

    fn settle(&mut self) {
        for _ in 0..32 {
            assert!(
                !self
                    .session
                    .service_with_pages(1, CEILING, &mut self.runtime)
                    .more
            );
        }
        assert!(!self.runtime.runnable());
    }

    fn ready_for(&mut self, handle: TextureHandle) -> Arc<TextureIntent> {
        self.progress(|host| {
            host.runtime
                .ready()
                .find(|ready| ready.intent.target().slot == handle.index())
                .map(|ready| ready.intent.clone())
        })
    }

    fn content_reads(&self) -> Vec<Key> {
        self.source.read.lock().unwrap().clone()
    }

    fn accept_frame(&mut self, intent: Option<Arc<TextureIntent>>, visible: &[TextureHandle]) {
        let mut frame = self.session.begin_frame(8).unwrap();
        let mut staged = None;
        let mut ancestor = None;
        if let Some(intent) = intent {
            let upload = frame
                .add_pass(Phase::Upload, ExecutionLane::WGPU, &[])
                .unwrap();
            let prepared = self
                .session
                .prepare_texture(intent.clone())
                .unwrap()
                .unwrap();
            let candidate = frame.stage_texture(upload, prepared, ()).unwrap();
            ancestor = Some(upload);
            staged = Some(candidate);
        }
        let epoch = if staged.is_some() {
            self.runtime.allocate_view_epoch().unwrap()
        } else {
            0
        };
        if !visible.is_empty() {
            let draw = frame
                .add_pass(Phase::Draw, ExecutionLane::WGPU, ancestor.as_slice())
                .unwrap();
            for &handle in visible {
                let lease = staged
                    .as_ref()
                    .filter(|candidate| candidate.intent().target().slot == handle.index())
                    .map(TextureCandidate::lease)
                    .unwrap_or_else(|| &self.runtime.resident(handle).unwrap().lease);
                let crate::streaming::session::ResourceShape::Texture { mips, .. } =
                    lease.descriptor().shape
                else {
                    panic!("expected texture receipt");
                };
                frame
                    .record_use(
                        draw,
                        lease,
                        ResourceUse {
                            range: ResourceRange::Texture {
                                base_mip: 0,
                                mip_count: mips,
                                base_layer: 0,
                                layer_count: 1,
                                aspects: AspectMask::COLOR,
                            },
                            usage: Usage::SAMPLED,
                            access: Access::Read,
                        },
                    )
                    .unwrap();
                frame.mark_visible(draw, lease).unwrap();
            }
        }
        let owner = self.session.owner();
        let mut receipt = frame.seal().unwrap();
        receipt.mark_flushed().unwrap();
        self.clock += 1;
        let token = receipt.id().completion(CompletionSource::WGPU, self.clock);
        let mut submitted = receipt.mark_submitted(&[token]).unwrap();
        for candidate in submitted.take_textures(owner).unwrap() {
            assert!(self.runtime.publish(candidate, epoch, self.clock));
        }
        for id in submitted.take_visible_textures(owner).unwrap() {
            self.runtime.mark_visible(id, self.clock);
        }
        assert!(self.retirement.complete(token));
    }

    fn visible(&mut self, handle: TextureHandle, pixels: [f32; 2], view: u32) {
        self.runtime.begin_view(view).unwrap();
        self.runtime.observe(Coverage {
            texture: handle,
            pixels,
            uv: [1.0, 1.0],
        });
        self.runtime.end_view(&self.session, true);
    }
}

#[test]
fn preferred_tail_then_visible_legal_upgrade_reads_only_actual_holes() {
    let mut host = Harness::new(playback_pack(Fault::None, false), ASTC, GPU_CAP);
    let (scene, instance) = host.install();
    let texture = instance.textures()[0];
    let handle = texture.handle();
    host.visible(handle, [100.0, 100.0], 0);
    let tail = host.ready_for(handle);
    assert_eq!(tail.key().key.part, 4);
    assert_eq!(tail.dimensions(), [5, 5]);
    assert_eq!(tail.mips(), 3);
    assert!(host.runtime.resident_info(handle).unwrap().image.is_none());
    host.accept_frame(Some(tail), &[]);
    for _ in 0..8 {
        host.session
            .service_with_pages(1, CEILING, &mut host.runtime);
    }
    assert!(host.runtime.ready().next().is_none());
    assert!(
        !host
            .runtime
            .resident_info(handle)
            .unwrap()
            .image
            .unwrap()
            .visible_use
    );
    host.accept_frame(None, &[handle]);
    let next = host.ready_for(handle);
    assert_eq!(next.key().key.part, 3);
    assert_eq!(next.dimensions(), [10, 10]);
    assert!(
        host.runtime
            .resident_info(handle)
            .unwrap()
            .image
            .unwrap()
            .visible_use
    );
    let compressed: Vec<_> = host
        .content_reads()
        .iter()
        .filter(|key| key.kind == ktx2::KTX2_MIP_KIND)
        .map(|key| key.part)
        .collect();
    assert_eq!(compressed, [6, 5, 4, 3]);
    host.accept_frame(Some(next), &[handle]);
    let info = host.runtime.resident_info(handle).unwrap();
    let image = info.image.unwrap();
    assert_eq!(
        (image.source_base, image.last_level, image.mip_count),
        (3, 6, 4)
    );
    assert!(image.visible_use);
    let stats = host.runtime.stats();
    assert_eq!(stats.reused_mip_bytes, 48);
    assert_eq!(stats.retained_tail_gpu_bytes, 48);
    assert_eq!(stats.published_bytes, stats.resident_gpu_bytes + 48);
    assert_eq!(
        (
            stats.staged_bytes,
            stats.flushed_bytes,
            stats.submitted_bytes
        ),
        (0, 0, 0)
    );
    assert!(host.runtime.trim_one(&host.session, handle, false));
    let down = host.runtime.resident_info(handle).unwrap().image.unwrap();
    assert_eq!(down.source_base, 4);
    assert!(down.view_epoch > image.view_epoch);
    assert!(host.runtime.unbind_cooked(&host.session, &scene, &instance));
    assert!(host.runtime.resident(handle).is_none());
}

#[test]
fn disabled_feature_and_malformed_prefix_use_independent_raw_fallback() {
    for (fault, enabled, expect_prefix) in [
        (Fault::None, wgpu::Features::empty(), false),
        (Fault::BadPrefix, ASTC, true),
    ] {
        let mut host = Harness::new(playback_pack(fault, false), enabled, GPU_CAP);
        let (scene, instance) = host.install();
        let texture = instance.textures()[0];
        host.runtime
            .request_texture_base(&host.session, &scene, texture, Some(4))
            .unwrap();
        let ready = host.ready_for(texture.handle());
        assert_eq!(ready.key().key.variant, 1);
        host.accept_frame(Some(ready), &[texture.handle()]);
        let info = host.runtime.resident_info(texture.handle()).unwrap();
        assert!(info.fallback);
        match info.last_failure.unwrap().reason {
            Rejection::Container(_) => assert!(expect_prefix),
            Rejection::Variant(_) => assert!(!expect_prefix),
            reason => panic!("incorrect fallback reason: {reason:?}"),
        }
        let reads = host.content_reads();
        assert_eq!(
            reads
                .iter()
                .any(|key| *key == TEST_ASSET.variant(0).prefix_key()),
            expect_prefix
        );
        assert!(
            !reads
                .iter()
                .any(|key| key.kind == ktx2::KTX2_MIP_KIND && key.variant == 0)
        );
    }
}

#[test]
fn group_waits_for_a_main_color_use_of_every_visible_tail() {
    let mut host = Harness::new(playback_pack(Fault::None, true), ASTC, GPU_CAP);
    let (_, instance) = host.install();
    let large = instance.textures()[0].handle();
    let small = instance.textures()[1].handle();
    host.runtime.begin_view(0).unwrap();
    host.runtime.observe(Coverage {
        texture: large,
        pixels: [120.0; 2],
        uv: [1.0; 2],
    });
    host.runtime.observe(Coverage {
        texture: small,
        pixels: [120.0; 2],
        uv: [1.0; 2],
    });
    host.runtime.end_view(&host.session, true);
    let first = host.ready_for(large);
    host.accept_frame(Some(first), &[large]);
    let second = host.ready_for(small);
    host.accept_frame(Some(second), &[]);
    for _ in 0..8 {
        host.session
            .service_with_pages(1, CEILING, &mut host.runtime);
    }
    assert!(host.runtime.ready().next().is_none());
    host.accept_frame(None, &[small]);
    let large_detail = host.ready_for(large);
    assert_eq!(large_detail.key().key.part, 3);
}

#[test]
fn bad_detail_isolated_after_tail_and_no_implicit_raw_upload() {
    let mut host = Harness::new(playback_pack(Fault::ShortMip(0), false), ASTC, GPU_CAP);
    let (_, instance) = host.install();
    let handle = instance.textures()[0].handle();
    host.visible(handle, [100.0, 100.0], 0);
    let tail = host.ready_for(handle);
    host.accept_frame(Some(tail), &[handle]);
    for base in (1..=3).rev() {
        let detail = host.ready_for(handle);
        assert_eq!(detail.key().key.part, base);
        host.accept_frame(Some(detail), &[handle]);
    }
    let allocation = host.runtime.resident(handle).unwrap().lease.id();
    let failure = host.progress(|host| {
        host.runtime
            .resident_info(handle)
            .unwrap()
            .last_failure
            .filter(|failure| matches!(failure.reason, Rejection::Page(StreamError::Pack(_))))
    });
    assert_eq!(failure.level, Some(0));
    assert_eq!(
        host.runtime.resident(handle).unwrap().lease.id(),
        allocation
    );
    assert!(!host.content_reads().iter().any(|key| key.variant == 1));
}

#[test]
fn blocked_ready_chain_does_not_exclude_small_peer_at_frame_limit_one() {
    let mut host = Harness::new(playback_pack(Fault::None, true), ASTC, GPU_CAP);
    let (scene, instance) = host.install();
    let first = instance.textures()[0];
    let second = instance.textures()[1];
    host.runtime
        .request_texture_base(&host.session, &scene, first, Some(4))
        .unwrap();
    let first_ready = host.ready_for(first.handle());
    let (_, device) = host.session.texture_ledgers();
    let _pressure = device
        .reserve(Cost {
            staging: GPU_CAP.staging - 256,
            ..Cost::default()
        })
        .unwrap();
    assert!(!host.session.texture_may_prepare(&first_ready));
    host.runtime
        .request_texture_base(&host.session, &scene, second, Some(2))
        .unwrap();
    let second_ready = host.ready_for(second.handle());
    assert!(host.session.texture_may_prepare(&second_ready));
    assert_eq!(host.runtime.max_candidates_per_frame(), 1);
    assert!(host.runtime.proposal_current(&first_ready));
    assert_eq!(host.runtime.ready().count(), 2);
    host.accept_frame(Some(second_ready), &[second.handle()]);
    assert!(host.runtime.proposal_current(&first_ready));
    assert!(host.runtime.resident(second.handle()).is_some());
}

#[test]
fn stale_ready_candidate_fails_publication_after_reassignment() {
    let mut host = Harness::new(playback_pack(Fault::None, false), ASTC, GPU_CAP);
    let (mut scene, instance) = host.install();
    let texture = instance.textures()[0];
    host.runtime
        .request_texture_base(&host.session, &scene, texture, Some(4))
        .unwrap();
    let intent = host.ready_for(texture.handle());
    let mut frame = host.session.begin_frame(8).unwrap();
    let upload = frame
        .add_pass(Phase::Upload, ExecutionLane::WGPU, &[])
        .unwrap();
    let pending = host
        .session
        .prepare_texture(intent.clone())
        .unwrap()
        .unwrap();
    frame.stage_texture(upload, pending, ()).unwrap();
    let epoch = host.runtime.allocate_view_epoch().unwrap();
    let mut receipt = frame.seal().unwrap();
    receipt.mark_flushed().unwrap();
    let token = receipt.id().completion(CompletionSource::WGPU, 1);
    let mut submitted = receipt.mark_submitted(&[token]).unwrap();
    let candidate = submitted
        .take_textures(host.session.owner())
        .unwrap()
        .pop()
        .unwrap();
    scene
        .update_texture(
            texture.handle(),
            engine_core::ImageData::solid(engine_core::Color::WHITE, 1, 1).unwrap(),
        )
        .unwrap();
    host.runtime.validate(&host.session, &scene, 8);
    assert!(!host.runtime.proposal_current(&intent));
    assert!(!host.runtime.publish(candidate, epoch, 1));
    assert!(host.runtime.resident(texture.handle()).is_none());
    assert!(host.retirement.complete(token));
}

#[test]
fn rejects_a_declared_tail_with_an_unaligned_intermediate_physical_base() {
    let (ill_shaped, _) = variant(0, TextureFormat::Astc5x5UnormSrgb, [90, 90], 4);
    let (fallback, _) = variant(1, TextureFormat::Rgba8UnormSrgb, [90, 90], 4);
    let texture = logical(fallback, vec![ill_shaped]);
    assert!(matches!(
        texture.native_candidate(
            &ill_shaped,
            GpuCaps {
                adapter_features: ASTC,
                device_features: ASTC,
                max_texture_dimension_2d: 4096,
            },
            |format| format.guaranteed_format_features(ASTC)
        ),
        Err(manifest::VariantError::Invalid(
            "unaligned physical mip base"
        ))
    ));
}

#[test]
fn lowering_permanent_ceiling_cancels_prepared_detail_but_keeps_the_tail() {
    let mut host = Harness::new(playback_pack(Fault::None, false), ASTC, GPU_CAP);
    let (_, instance) = host.install();
    let handle = instance.textures()[0].handle();
    host.visible(handle, [120.0; 2], 0);
    let tail = host.ready_for(handle);
    host.accept_frame(Some(tail), &[handle]);
    let tail_allocation = host.runtime.resident(handle).unwrap().lease.id();
    let detail = host.ready_for(handle);
    assert!(detail.bytes() > 64);
    host.runtime.set_service_ceiling(&host.session, 64).unwrap();
    assert!(!host.runtime.proposal_current(&detail));
    assert_eq!(
        host.runtime.resident(handle).unwrap().lease.id(),
        tail_allocation
    );
    assert_eq!(host.runtime.stats().max_page_bytes, 64);
    assert_eq!(host.runtime.stats().max_upload_bytes, 64);
}

#[test]
fn alternating_view_slots_keep_the_fine_reason_until_it_is_cleared() {
    let mut host = Harness::new(playback_pack(Fault::None, false), ASTC, GPU_CAP);
    let (_, instance) = host.install();
    let handle = instance.textures()[0].handle();
    host.visible(handle, [120.0; 2], 1);
    let tail = host.ready_for(handle);
    host.accept_frame(Some(tail), &[handle]);
    let detail = host.ready_for(handle);
    host.accept_frame(Some(detail), &[handle]);
    for _ in 0..4 {
        host.visible(handle, [1.0; 2], 0);
        host.visible(handle, [120.0; 2], 1);
        assert_eq!(
            host.runtime.resident_info(handle).unwrap().requested_base,
            Some(0)
        );
    }
    assert!(host.runtime.clear_view(&host.session, 1));
    assert!(
        host.runtime
            .resident_info(handle)
            .unwrap()
            .requested_base
            .unwrap()
            >= 4
    );
}

#[test]
fn permanent_staging_peak_refuses_before_mip_reads_and_goes_idle() {
    let mut host = Harness::new(
        playback_pack(Fault::None, false),
        ASTC,
        Cost {
            staging: 511,
            ..GPU_CAP
        },
    );
    let (scene, instance) = host.install();
    let texture = instance.textures()[0];
    host.runtime
        .request_texture_base(&host.session, &scene, texture, Some(4))
        .unwrap();
    host.progress(|host| {
        (host.runtime.resident_info(texture.handle()).unwrap().state
            == super::super::TextureState::Failed)
            .then_some(())
    });
    assert!(
        !host
            .content_reads()
            .iter()
            .any(|key| key.kind == ktx2::KTX2_MIP_KIND)
    );
    assert!(
        !host
            .session
            .service_with_pages(1, CEILING, &mut host.runtime)
            .more
    );
    assert!(!host.runtime.runnable());
    assert_eq!(host.runtime.stats().captured_mip_bytes, 0);
}

#[test]
fn review_feasible_tail_behind_two_ready_budget_waiters() {
    let mut host = Harness::new(playback_pack(Fault::None, true), ASTC, GPU_CAP);
    let (mut scene, first_instance) = host.install();
    let second_instance = host.peer(&mut scene);
    let mut big = Vec::new();
    for instance in [&first_instance, &second_instance] {
        let texture = instance.textures()[0];
        host.runtime
            .request_texture_base(&host.session, &scene, texture, Some(4))
            .unwrap();
        big.push(host.ready_for(texture.handle()));
    }
    let (_, device) = host.session.texture_ledgers();
    let pressure = device
        .reserve(Cost {
            gpu: GPU_CAP.gpu - 4,
            ..Cost::default()
        })
        .unwrap();
    assert!(
        big.iter()
            .all(|intent| !host.session.texture_may_prepare(intent))
    );
    let third = first_instance.textures()[1];
    host.runtime
        .request_texture_base(&host.session, &scene, third, Some(2))
        .unwrap();

    let before = host.content_reads().len();
    let third_ready = host.ready_for(third.handle());
    assert_eq!(third_ready.bytes(), 4);
    assert_eq!(host.runtime.ready().count(), 3);
    assert!(
        big.iter()
            .all(|intent| host.runtime.proposal_current(intent))
    );
    assert_eq!(host.content_reads().len() - before, 2);
    assert!(host.session.texture_may_prepare(&third_ready));
    host.accept_frame(Some(third_ready), &[third.handle()]);
    let image = host
        .runtime
        .resident_info(third.handle())
        .unwrap()
        .image
        .unwrap();
    assert_eq!(image.source_base, 2);
    assert_eq!(device.used().gpu, device.cap().gpu);

    host.settle();
    assert_eq!(host.content_reads().len() - before, 2);
    assert!(
        big.iter()
            .all(|intent| !host.session.texture_may_prepare(intent))
    );
    while host.wake.try_recv().is_ok() {}
    drop(pressure);
    host.wake.recv_timeout(TIMEOUT).unwrap();
    for (intent, instance) in big.into_iter().zip([&first_instance, &second_instance]) {
        assert!(host.session.texture_may_prepare(&intent));
        assert!(host.runtime.proposal_current(&intent));
        host.accept_frame(Some(intent), &[instance.textures()[0].handle()]);
    }
    assert_eq!(host.content_reads().len() - before, 2);
    assert_eq!(device.used().gpu, 100);
    assert_eq!(host.runtime.stats().published_bytes, 100);
    eprintln!(
        "small tail published at cap, then both blocked proposals recovered: published=100 new_reads=2"
    );
}

fn two_ready(host: &mut Harness) -> (Scene, [CookedInstance; 2], [Arc<TextureIntent>; 2]) {
    let (mut scene, first) = host.install();
    let second = host.peer(&mut scene);
    let ready = [&first, &second].map(|instance| {
        let texture = instance.textures()[0];
        host.runtime
            .request_texture_base(&host.session, &scene, texture, Some(4))
            .unwrap();
        host.ready_for(texture.handle())
    });
    (scene, [first, second], ready)
}

#[test]
fn overflow_discovers_parked_prefixes_and_resumes_at_real_grant() {
    let mut host = Harness::new(playback_pack(Fault::None, true), ASTC, GPU_CAP);
    let (mut scene, [first, _second], ready) = two_ready(&mut host);
    let extra = [
        host.peer(&mut scene),
        host.peer(&mut scene),
        host.peer(&mut scene),
    ];
    let (global, device) = host.session.texture_ledgers();
    // Leave enough staging and global GPU for the small tail only.
    let _gpu = global
        .reserve(Cost {
            gpu: GLOBAL_CAP.gpu - 4,
            ..Cost::default()
        })
        .unwrap();
    let _staging = device
        .reserve(Cost {
            staging: GPU_CAP.staging - 256,
            ..Cost::default()
        })
        .unwrap();
    host.runtime.set_upload_allowance(0);
    host.runtime.set_receipt_available(false);
    for peer in &extra {
        host.runtime
            .request_texture_base(&host.session, &scene, peer.textures()[0], Some(4))
            .unwrap();
    }
    let small = first.textures()[1];
    host.runtime
        .request_texture_base(&host.session, &scene, small, Some(2))
        .unwrap();
    let before = host.content_reads().len();
    host.settle();
    assert_eq!(host.content_reads().len(), before);

    host.runtime.set_receipt_available(true);
    host.progress(|host| {
        extra
            .iter()
            .map(|peer| peer.textures()[0])
            .chain([small])
            .all(|texture| {
                host.runtime
                    .resident_info(texture.handle())
                    .unwrap()
                    .last_failure
                    .is_some_and(|failure| matches!(failure.reason, Rejection::Budget))
            })
            .then_some(())
    });
    host.settle();
    let reads = host.content_reads();
    assert!(
        reads[before..]
            .iter()
            .all(|key| key.kind == ktx2::KTX2_PREFIX_KIND)
    );
    assert!(reads[before..].contains(&TEST_ASSET.variant(2).prefix_key()));
    assert_eq!(host.runtime.ready().count(), 2);

    host.runtime.set_upload_allowance(4);
    let third = host.ready_for(small.handle());
    host.runtime.set_upload_allowance(0);
    host.settle();
    assert!(host.runtime.proposal_current(&third));
    host.runtime.set_upload_allowance(4);
    assert!(host.session.texture_may_prepare(&third));
    let first_pass = host
        .runtime
        .next_ready_after(None, Some(extra[0].textures()[0].handle()))
        .unwrap();
    assert_eq!(first_pass.intent.target().slot, ready[0].target().slot);
    let second_pass = host
        .runtime
        .next_ready_after(
            Some((false, first.textures()[0].handle())),
            Some(extra[0].textures()[0].handle()),
        )
        .unwrap();
    assert_eq!(second_pass.intent.target().slot, small.handle().index());
    host.accept_frame(Some(third), &[small.handle()]);
    assert_eq!(global.used().gpu, GLOBAL_CAP.gpu);
    assert_eq!(host.content_reads().len(), reads.len() + 1);
    host.settle();
    assert!(
        ready
            .iter()
            .all(|intent| host.runtime.proposal_current(intent))
    );
}

#[test]
fn retention_pressure_uses_one_oldest_blocked_payload_and_keeps_checked_prefix() {
    let mut host = Harness::new(playback_pack(Fault::None, true), ASTC, GPU_CAP);
    let (scene, [first, _second], [older, younger]) = two_ready(&mut host);
    let small = first.textures()[1];
    host.runtime.set_upload_allowance(0);
    host.runtime
        .request_texture_base(&host.session, &scene, small, Some(2))
        .unwrap();
    host.progress(|host| {
        host.runtime
            .resident_info(small.handle())
            .unwrap()
            .last_failure
            .filter(|failure| matches!(failure.reason, Rejection::Budget))
    });
    let retained = host.runtime.loads.retained.clone();
    let retention = retained
        .reserve(cpu(retained.cap().cpu - retained.used().cpu))
        .unwrap();
    let before = host.content_reads().len();

    host.runtime.set_upload_allowance(4);
    let ready = host.ready_for(small.handle());
    assert!(!host.runtime.proposal_current(&older));
    assert!(host.runtime.proposal_current(&younger));
    assert_eq!(
        &host.content_reads()[before..],
        &[TEST_ASSET.variant(2).mip_key(2)]
    );
    host.accept_frame(Some(ready), &[small.handle()]);
    host.settle();
    drop(retention);
    host.settle();
    assert_eq!(host.content_reads().len(), before + 1);

    host.runtime.set_upload_allowance(u64::MAX);
    let recovered = host.ready_for(first.textures()[0].handle());
    assert_ne!(recovered.epoch(), older.epoch());
    assert_eq!(recovered.bytes(), older.bytes());
    assert!(
        host.content_reads()[before + 1..]
            .iter()
            .all(|key| key.kind == ktx2::KTX2_MIP_KIND)
    );
    host.accept_frame(Some(recovered), &[first.textures()[0].handle()]);
    assert!(
        host.runtime
            .resident(first.textures()[0].handle())
            .is_some()
    );
}

#[test]
fn prefix_reclamation_keeps_publication_pending_proposal_pinned_after_retirement() {
    let mut host = Harness::new(playback_pack(Fault::None, true), ASTC, GPU_CAP);
    let (scene, [first, second], [pinned, peer]) = two_ready(&mut host);
    let mut frame = host.session.begin_frame(8).unwrap();
    let upload = frame
        .add_pass(Phase::Upload, ExecutionLane::WGPU, &[])
        .unwrap();
    let prepared = host
        .session
        .prepare_texture(pinned.clone())
        .unwrap()
        .unwrap();
    drop(frame.stage_texture(upload, prepared, ()).unwrap());
    let mut receipt = frame.seal().unwrap();
    receipt.mark_flushed().unwrap();
    let token = receipt.id().completion(CompletionSource::WGPU, 1);
    let mut submitted = receipt.mark_submitted(&[token]).unwrap();
    assert!(host.retirement.complete(token));
    assert!(pinned.pinned());

    let small = first.textures()[1];
    host._hub.trim(0);
    let (global, _) = host.session.texture_ledgers();
    let consumer = host.session.texture_consumer();
    let prefix_key = TEST_ASSET.variant(2).prefix_key();
    let prefix = consumer
        .entry(ResourceKey {
            source: TEST_SOURCE,
            key: prefix_key,
        })
        .unwrap();
    let keep = consumer.capture_headroom(prefix.decoded, true).unwrap().cpu;
    let pressure = global
        .reserve(cpu(global.cap().cpu - global.used().cpu - keep))
        .unwrap();
    let before = host.content_reads().len();
    host.runtime.set_upload_allowance(4);
    host.runtime
        .request_texture_base(&host.session, &scene, small, Some(2))
        .unwrap();

    let third = host.ready_for(small.handle());
    assert!(host.runtime.proposal_current(&pinned));
    assert!(!host.runtime.proposal_current(&peer));
    assert_eq!(
        &host.content_reads()[before..],
        &[prefix_key, TEST_ASSET.variant(2).mip_key(2)]
    );
    host.accept_frame(Some(third), &[small.handle()]);
    let epoch = host.runtime.allocate_view_epoch().unwrap();
    for candidate in submitted.take_textures(host.session.owner()).unwrap() {
        assert!(host.runtime.publish(candidate, epoch, 1));
    }
    assert!(!pinned.pinned());
    assert!(
        host.runtime
            .resident(first.textures()[0].handle())
            .is_some()
    );

    drop(pressure);
    host.runtime.set_upload_allowance(u64::MAX);
    let recovered = host.ready_for(second.textures()[0].handle());
    assert_ne!(recovered.epoch(), peer.epoch());
    assert!(host.content_reads()[before + 2..].contains(&TEST_ASSET.variant(0).prefix_key()));
}

#[test]
fn local_retention_wait_wakes_after_external_hold_releases() {
    let mut host = Harness::new(playback_pack(Fault::None, true), ASTC, GPU_CAP);
    let (scene, instance) = host.install();
    let small = instance.textures()[1];
    let retained = host.runtime.loads.retained.clone();
    let pressure = retained
        .reserve(cpu(retained.cap().cpu - retained.used().cpu))
        .unwrap();
    let before = host.content_reads().len();
    host.runtime
        .request_texture_base(&host.session, &scene, small, Some(2))
        .unwrap();
    host.progress(|host| {
        host.runtime
            .resident_info(small.handle())
            .unwrap()
            .last_failure
            .filter(|failure| matches!(failure.reason, Rejection::Budget))
    });
    host.settle();
    while host.wake.try_recv().is_ok() {}
    assert!(host.wake.recv_timeout(Duration::from_millis(25)).is_err());
    assert_eq!(host.content_reads().len(), before);
    drop(pressure);
    host.wake.recv_timeout(TIMEOUT).unwrap();
    let ready = host.ready_for(small.handle());
    host.accept_frame(Some(ready), &[small.handle()]);
    assert_eq!(host.content_reads().len() - before, 2);
}

#[test]
fn overflow_waits_until_a_deferred_frame_releases_its_slot() {
    let mut host = Harness::new(playback_pack(Fault::None, true), ASTC, GPU_CAP);
    let (scene, [first, second], [first_intent, second_intent]) = two_ready(&mut host);
    let mut frame = host.session.begin_frame(8).unwrap();
    let upload = frame
        .add_pass(Phase::Upload, ExecutionLane::WGPU, &[])
        .unwrap();
    let prepared = host
        .session
        .prepare_texture(first_intent.clone())
        .unwrap()
        .unwrap();
    drop(frame.stage_texture(upload, prepared, ()).unwrap());
    let deferred = frame.seal().unwrap().defer().unwrap();
    let small = second.textures()[1];
    host.runtime.set_upload_allowance(4);
    host.runtime
        .request_texture_base(&host.session, &scene, small, Some(2))
        .unwrap();
    let before = host.content_reads().len();
    host.settle();
    assert!(first_intent.pinned());
    assert_eq!(host.content_reads().len(), before);
    while host.wake.try_recv().is_ok() {}

    deferred.discard();
    host.wake.recv_timeout(TIMEOUT).unwrap();
    let ready = host.ready_for(small.handle());
    assert!(!first_intent.pinned());
    assert!(host.runtime.proposal_current(&first_intent));
    assert!(host.runtime.proposal_current(&second_intent));
    assert_eq!(host.content_reads().len() - before, 2);
    host.accept_frame(Some(ready), &[small.handle()]);
    assert!(
        host.runtime
            .resident(first.textures()[0].handle())
            .is_none()
    );
}

#[test]
fn cpu_reclamation_combines_two_blocked_chains_without_demoting_published_detail() {
    let mut host = Harness::new(
        playback_pack_with_tail(Fault::None, Some(([1, 64], 0))),
        ASTC,
        GPU_CAP,
    );
    let (mut scene, instance) = host.install();
    let peers = [host.peer(&mut scene), host.peer(&mut scene)];
    let wide = instance.textures()[0];
    let handle = wide.handle();
    host.runtime
        .request_texture_base(&host.session, &scene, wide, Some(1))
        .unwrap();
    for base in (1..=4).rev() {
        let ready = host.ready_for(handle);
        assert_eq!(ready.key().key.part, base);
        host.accept_frame(Some(ready), &[handle]);
    }
    let active = host.runtime.resident(handle).unwrap().lease.id();
    let tall = peers.each_ref().map(|peer| {
        let texture = peer.textures()[1];
        host.runtime
            .request_texture_base(&host.session, &scene, texture, Some(0))
            .unwrap();
        host.ready_for(texture.handle())
    });
    let (_, device) = host.session.texture_ledgers();
    let staging = device
        .reserve(Cost {
            staging: GPU_CAP.staging - 33 * 256,
            ..Cost::default()
        })
        .unwrap();
    assert!(
        tall.iter()
            .all(|intent| !host.session.texture_may_prepare(intent))
    );
    let retained = host.runtime.loads.retained.clone();
    let pressure = retained
        .reserve(cpu(retained.cap().cpu - retained.used().cpu - 2048))
        .unwrap();
    let before = host.content_reads().len();

    host.runtime
        .request_texture_base(&host.session, &scene, wide, Some(0))
        .unwrap();
    let detail = host.ready_for(handle);
    assert!(
        tall.iter()
            .all(|intent| !host.runtime.proposal_current(intent))
    );
    assert_eq!(detail.key().key.part, 0);
    assert_eq!(detail.staging_bytes(), 33 * 256);
    assert_eq!(host.runtime.resident(handle).unwrap().lease.id(), active);
    assert_eq!(
        &host.content_reads()[before..],
        &[TEST_ASSET.variant(0).mip_key(0)]
    );
    host.accept_frame(Some(detail), &[handle]);
    assert_ne!(host.runtime.resident(handle).unwrap().lease.id(), active);

    host.settle();
    drop(pressure);
    drop(staging);
    for (peer, previous) in peers.iter().zip(tall) {
        let recovered = host.ready_for(peer.textures()[1].handle());
        assert_ne!(recovered.epoch(), previous.epoch());
    }
}
