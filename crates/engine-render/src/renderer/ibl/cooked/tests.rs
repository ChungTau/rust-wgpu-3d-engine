#![cfg(test)]

use super::*;
use crate::streaming::codec::TextureEncoding;
use crate::streaming::ktx2;
use crate::streaming::manifest::{
    AssetKey, AssetManifest, CookedTexture, Limits, SourcePrecision, TextureVariant, Transfer,
};
use crate::streaming::session::{CompletionSource, Retirement, SessionLimits, StreamSession};
use crate::streaming::texture::{CookedInstance, TextureLimits};
use crate::streaming::{
    Budget, Cost, MemorySource, PackLimits, PackWriter, SourceId, SourceStatus, StreamHub,
    StreamLimits,
};
use crate::{
    EncodedFrame, GpuConfig, GpuContext, NoHooks, OffscreenTarget, RenderSettings,
    ResourceRetention,
};
use engine_core::{Camera, Color, half::f16_bits_to_f32};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

const WAIT: Duration = Duration::from_secs(8);
const SOURCE: SourceId = SourceId {
    namespace: 0x72374942,
    version: 1,
};
const ASSET: AssetKey = AssetKey {
    asset: 1,
    revision: 1,
};
const WIDTH: u32 = 64;
const HEIGHT: u32 = 32;
const TAIL: [f32; 4] = [-0.5, 2.0, 0.25, 1.0];
const MIDDLE: [f32; 4] = [1.5, 0.125, -0.375, 1.0];
const DETAIL: [f32; 4] = [-0.25, 0.75, 1.75, 1.0];

fn source(sh: bool, full_width: u32) -> Arc<MemorySource> {
    let limits = Limits::default();
    let ktx_limits = ktx2::Limits::default();
    let levels: Vec<Vec<u8>> = (0..=full_width.ilog2())
        .map(|mip| {
            let color = match mip {
                0 => DETAIL,
                1 => MIDDLE,
                _ => TAIL,
            };
            let width = (full_width >> mip).max(1);
            let height = (HEIGHT >> mip).max(1);
            let mut row = Vec::with_capacity(width as usize * 16);
            for x in 0..width {
                let mut texel = color;
                if full_width == WIDTH && mip == 2 && (x == 0 || x == width - 1) {
                    texel[0] = if x == 0 { -0.25 } else { 0.75 };
                }
                row.extend_from_slice(bytemuck::bytes_of(&texel));
            }
            row.repeat(height as usize)
        })
        .collect();
    let levels: Vec<_> = levels.iter().map(Vec::as_slice).collect();
    let bytes = ktx2::write(
        TextureFormat::Rgba32Float,
        full_width,
        HEIGHT,
        &levels,
        ktx_limits,
    )
    .unwrap();
    let key = ASSET.variant(1);
    let pages = ktx2::File::parse(&bytes, ktx_limits)
        .unwrap()
        .pack_pages(key)
        .unwrap();
    // A distinct, rotated positive-Y irradiance lobe verifies that the
    // authenticated manifest's SH is used, independently of the sky pixels.
    let coefficients = ShIrradiance::from_fn(32, 16, |d| Vec3::new(0.25, 0.75, 0.5) * (d.y + 1.0))
        .coefficients
        .map(|v| v.to_array());
    let page = AssetManifest {
        key: ASSET,
        geometry: None,
        materials: Vec::new(),
        textures: vec![CookedTexture {
            name: None,
            role: TextureRole::EnvironmentHdr,
            transfer: Transfer::Linear,
            source_precision: SourcePrecision::Float(32),
            source_dimensions: [full_width, HEIGHT],
            target_dimensions: [full_width, HEIGHT],
            has_alpha: false,
            alpha_cutoff: None,
            exact_height: false,
            signed_hdr: true,
            environment_sh: sh.then_some(coefficients),
            fallback: TextureVariant {
                key,
                encoding: TextureEncoding::native(
                    TextureFormat::Rgba32Float,
                    Decode::Direct,
                    Sampling::TexelLoad,
                ),
                blob_len: bytes.len() as u64,
                base_dimensions: [full_width, HEIGHT],
                tail_base: 2,
            },
            preferred: Vec::new(),
        }],
    }
    .encode_page(limits)
    .unwrap();
    let mut writer = PackWriter::new(PackLimits::default());
    page.push_to(&mut writer).unwrap();
    writer.push_blob(&bytes, &pages).unwrap();
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::var_os("CARGO_TARGET_DIR")
        .map_or_else(std::env::temp_dir, std::path::PathBuf::from);
    let path = dir.join(format!(
        "r7-hdr-{}-{}.w3d",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    writer.finish(&path).unwrap();
    let bytes = std::fs::read(&path).unwrap();
    std::fs::remove_file(path).unwrap();
    Arc::new(MemorySource::new(SOURCE, bytes.into()))
}

struct Rig {
    gpu: GpuContext,
    renderer: Renderer,
    scene: Scene,
    target: OffscreenTarget,
    _hub: StreamHub,
    retirement: Retirement,
    instance: CookedInstance,
    asset: crate::streaming::texture::CookedAsset,
    texture: crate::Scoped<TextureHandle>,
    uploads: UploadQueue,
    deferred: UploadQueue,
    serial: u64,
}

impl Rig {
    fn new(gpu_bytes: u64, limits: SessionLimits, sh: bool) -> Option<Self> {
        Self::with_width(gpu_bytes, limits, sh, WIDTH)
    }

    fn with_width(gpu_bytes: u64, limits: SessionLimits, sh: bool, width: u32) -> Option<Self> {
        let gpu = match GpuContext::new_headless(&GpuConfig::default()) {
            Ok(gpu) => gpu,
            Err(error) if std::env::var("W3D_REQUIRE_GPU").as_deref() == Ok("1") => {
                panic!("{error}")
            }
            Err(error) => {
                eprintln!("SKIPPED (no GPU adapter): {error}");
                return None;
            }
        };
        let info = gpu.device().adapter_info();
        eprintln!("backend={:?}, adapter={}", info.backend, info.name);
        let budget = || {
            Budget::new(Cost {
                cpu: 32 << 20,
                gpu: gpu_bytes,
                staging: 1 << 20,
                slots: 1024,
            })
        };
        let hub = StreamHub::new(budget(), StreamLimits::default()).unwrap();
        let thread = std::thread::current();
        let consumer = hub.subscribe(Arc::new(move || thread.unpark())).unwrap();
        hub.open(source(sh, width), PackLimits::default()).unwrap();
        let mut renderer = Renderer::new(
            gpu.device(),
            RenderSettings {
                sample_count: 1,
                ..Default::default()
            },
        );
        let retirement = renderer
            .attach_streaming(StreamSession::new(consumer, budget(), limits).unwrap())
            .unwrap();
        renderer
            .enable_cooked(gpu.texture_capabilities(), TextureLimits::default())
            .unwrap();
        let mut scene = Scene::new();
        scene.set_retention(ResourceRetention::KeepCpuCopies);
        scene.set_clear_color(Color::BLACK);
        scene.set_camera(Camera::orthographic(2.0, 0.1, 100.0).looking_at(
            Vec3::new(0.0, 0.0, 5.0),
            Vec3::ZERO,
            Vec3::Y,
        ));
        let deadline = Instant::now() + WAIT;
        while !matches!(hub.source_status(SOURCE), Some(SourceStatus::Ready)) {
            assert!(Instant::now() < deadline, "{:?}", hub.source_status(SOURCE));
            std::thread::park_timeout(Duration::from_millis(2));
        }
        let ticket = renderer.request_cooked(&scene, SOURCE, ASSET).unwrap();
        let asset = loop {
            renderer.service_streaming(&scene, 32, 1 << 20);
            if let Some(asset) = renderer.take_cooked(ticket).unwrap() {
                break asset;
            }
            assert!(Instant::now() < deadline);
            std::thread::park_timeout(Duration::from_millis(2));
        };
        let instance = scene.add_cooked(&asset).unwrap();
        renderer.bind_cooked(&scene, &instance).unwrap();
        let texture = instance.textures()[0];
        let target = OffscreenTarget::new(gpu.device(), 32, 32, CUBE_FORMAT).unwrap();
        Some(Self {
            gpu,
            renderer,
            scene,
            target,
            _hub: hub,
            retirement,
            instance,
            asset,
            texture,
            uploads: UploadQueue::new(),
            deferred: UploadQueue::new(),
            serial: 0,
        })
    }

    fn environment(&mut self) {
        assert!(self.scene.set_environment(Some(Environment {
            cube_size: 16,
            ..Environment::new(EnvironmentSource::Equirect(
                self.scene.resolve(self.texture).unwrap()
            ))
        })));
    }

    fn encode(&mut self) -> EncodedFrame {
        self.renderer.service_streaming(&self.scene, 32, 1 << 20);
        self.renderer
            .encode(
                self.gpu.device(),
                &mut self.scene,
                &self.target.frame_target(),
                &mut NoHooks,
                &mut self.uploads,
            )
            .unwrap()
    }

    fn submit(&mut self, frame: EncodedFrame, accept: bool) {
        let mut receipt = self.renderer.take_stream_receipt(&self.scene).unwrap();
        if let Some(receipt) = &mut receipt {
            receipt.mark_flushed().unwrap();
        }
        self.deferred.flush(self.gpu.queue());
        self.uploads.flush(self.gpu.queue());
        let index = self.gpu.queue().submit([frame.commands]).unwrap();
        let completion = receipt.map(|mut receipt| {
            self.serial += 1;
            let token = receipt.id().completion(CompletionSource::WGPU, self.serial);
            let mut evidence = receipt.mark_submitted(&[token]).unwrap();
            if accept {
                self.renderer
                    .publish_stream_frame(&self.scene, &mut evidence)
                    .unwrap();
            }
            token
        });
        self.gpu
            .device()
            .poll(wgpu::PollType::Wait {
                submission_index: Some(index),
                timeout: Some(WAIT),
            })
            .unwrap();
        if let Some(token) = completion {
            assert!(self.retirement.complete(token));
        }
        assert!(self.gpu.errors().take().is_empty());
    }

    fn next_bake(&mut self) -> EncodedFrame {
        let deadline = Instant::now() + WAIT;
        loop {
            let frame = self.encode();
            if frame.stats.environment_bakes > 0 {
                return frame;
            }
            self.submit(frame, true);
            let errors = self.renderer.take_errors();
            assert!(errors.is_empty(), "{errors:?}");
            assert!(
                Instant::now() < deadline,
                "{:?}",
                self.renderer.resident_info(&self.scene, self.texture)
            );
            std::thread::park_timeout(Duration::from_millis(2));
        }
    }

    fn resident(&self) -> Option<crate::streaming::texture::ResidentImage> {
        self.renderer
            .resident_info(&self.scene, self.texture)?
            .image
    }

    fn baked(&self) -> &BakedEnvironment {
        self.renderer.environment.as_ref().unwrap()
    }

    fn baked_base(&self) -> u32 {
        let SourceKey::Cooked(key) = &self.baked().source else {
            panic!("ordinary bake")
        };
        key.base
    }
}

fn read_half_pixel(gpu: &GpuContext, texture: &wgpu::Texture, origin: wgpu::Origin3d) -> [f32; 4] {
    let device = gpu.device();
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("HDR test readback"),
        size: 256,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: None,
                rows_per_image: None,
            },
        },
        wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
    );
    let index = gpu.queue().submit([encoder.finish()]).unwrap();
    let (send, recv) = mpsc::sync_channel(1);
    staging
        .slice(..8)
        .map_async(wgpu::MapMode::Read, move |result| {
            send.send(result).unwrap()
        });
    device
        .poll(wgpu::PollType::Wait {
            submission_index: Some(index),
            timeout: Some(WAIT),
        })
        .unwrap();
    recv.recv_timeout(WAIT).unwrap().unwrap();
    let slice = staging.slice(..8).get_mapped_range().unwrap();
    std::array::from_fn(|index| {
        f16_bits_to_f32(u16::from_le_bytes([slice[2 * index], slice[2 * index + 1]]))
    })
}

fn near(expected: [f32; 4], actual: [f32; 4]) {
    assert!(
        std::iter::zip(expected, actual).all(|(a, b)| (a - b).abs() < 0.005),
        "expected={expected:?}, actual={actual:?}"
    );
}

#[test]
fn environment_tail_detail_acceptance_and_defer_are_atomic_on_gpu() {
    let Some(mut rig) = Rig::new(
        2 << 20,
        SessionLimits {
            max_frames: 1,
            ..Default::default()
        },
        true,
    ) else {
        return;
    };
    rig.environment();
    let revision = rig.scene.resource_revision;
    let first = rig.next_bake();
    assert!(rig.renderer.environment.is_none());
    rig.submit(first, true);
    assert_eq!(rig.baked_base(), 2);
    let tail_id = rig.baked().id;
    let at = wgpu::Origin3d { x: 8, y: 8, z: 1 };
    near(
        TAIL,
        read_half_pixel(&rig.gpu, &rig.baked()._textures[0], at),
    );
    near(
        TAIL,
        read_half_pixel(&rig.gpu, &rig.baked()._textures[1], at),
    );
    assert!(rig.baked().sh.irradiance(Vec3::Y).y > rig.baked().sh.irradiance(-Vec3::Y).y + 0.3);
    assert!(rig.resident().unwrap().visible_use);
    // The +Z cube face straddles U=0. At these texel centres both
    // results blend the opposite equirectangular edge with the near edge.
    for x in [7, 8] {
        let s = (x as f32 + 0.5) / 8.0 - 1.0;
        let u = s.atan2(-1.0) / std::f32::consts::TAU + 0.5;
        let at = u * 16.0 - 0.5;
        let expected = 0.75 + (-0.25 - 0.75) * (at - at.floor());
        let actual = read_half_pixel(
            &rig.gpu,
            &rig.baked()._textures[0],
            wgpu::Origin3d { x, y: 8, z: 4 },
        );
        near([expected, TAIL[1], TAIL[2], 1.0], actual);
    }

    let upgrade = rig.next_bake();
    assert_eq!(rig.baked().id, tail_id);
    let staged = rig.renderer.streaming_stats().unwrap().device.staging;
    rig.renderer.frame_dropped();
    drop(upgrade);
    rig.uploads.defer_into(&mut rig.deferred);
    assert!(
        rig.renderer
            .cooked_environment
            .as_ref()
            .unwrap()
            .pending
            .is_none()
    );
    assert_eq!(rig.baked().id, tail_id);
    assert!(rig.renderer.streaming_stats().unwrap().device.staging < staged);

    struct FailAfterMain;
    impl crate::FrameHooks for FailAfterMain {
        fn stages(&mut self) -> crate::FrameStages {
            crate::FrameStages::NONE.with(crate::FrameStage::AfterMainPass)
        }

        fn encode_stage(
            &mut self,
            _: crate::FrameStage,
            _: &mut crate::FrameContext<'_>,
        ) -> Result<(), String> {
            Err("test late frame failure".to_owned())
        }
    }
    let failed = rig.renderer.encode_frame(
        rig.gpu.device(),
        &mut rig.scene,
        &rig.target.frame_target(),
        &mut FailAfterMain,
        &mut rig.uploads,
    );
    assert!(matches!(failed, Err(error) if error.to_string().contains("test late frame failure")));
    rig.uploads.discard();
    rig.deferred.discard();
    assert_eq!(rig.baked().id, tail_id);
    assert!(
        rig.renderer
            .cooked_environment
            .as_ref()
            .unwrap()
            .pending
            .is_none()
    );

    let retry = rig.next_bake();
    assert_eq!(rig.baked().id, tail_id);
    rig.submit(retry, true);
    assert_eq!(rig.baked_base(), 1);
    let middle_id = rig.baked().id;
    assert_ne!(middle_id, tail_id);
    near(
        MIDDLE,
        read_half_pixel(&rig.gpu, &rig.baked()._textures[0], at),
    );
    assert_eq!(rig.scene.resource_revision, revision);
    let full = rig.next_bake();
    // Positive queue execution without host acceptance (e.g. failed
    // present) cannot publish a provisional source or derived bundle.
    rig.submit(full, false);
    assert_eq!(rig.baked().id, middle_id);
    assert_eq!(rig.resident().unwrap().source_base, 1);
    let guaranteed = rig.next_bake();
    rig.submit(guaranteed, true);
    assert_eq!(rig.baked_base(), 0);
    let full_id = rig.baked().id;
    assert_ne!(middle_id, full_id);

    for size in [1.5, 2.5, 1.5] {
        rig.scene
            .set_camera(Camera::orthographic(size, 0.1, 100.0).looking_at(
                Vec3::new(0.0, 0.0, 5.0),
                Vec3::ZERO,
                Vec3::Y,
            ));
        let frame = rig.encode();
        assert_eq!(frame.stats.environment_bakes, 0);
        rig.submit(frame, true);
        assert_eq!(rig.baked().id, full_id);
    }

    rig.scene.set_environment(None);
    let frame = rig.encode();
    rig.submit(frame, true);
    assert!(rig.renderer.environment.is_none());
    assert!(
        rig.renderer
            .resident_info(&rig.scene, rig.texture)
            .unwrap()
            .requested_base
            .is_none()
    );
    assert!(rig.renderer.take_errors().is_empty());
}

#[test]
fn accepted_pack_irradiance_lights_rotated_surface_normals() {
    use engine_core::{
        AmbientLight, DirectionalLight,
        glam::{Mat4, Vec2},
        primitives,
    };

    let Some(mut rig) = Rig::new(2 << 20, SessionLimits::default(), true) else {
        return;
    };
    rig.environment();
    rig.scene.set_ambient(AmbientLight::new(Color::WHITE, 0.0));
    rig.scene
        .set_directional(DirectionalLight::new(-Vec3::Z, Color::WHITE, 0.0));
    let mat = rig
        .scene
        .add_material(crate::Material::lit(Color::WHITE))
        .unwrap();
    let mesh = rig
        .scene
        .add_mesh(primitives::quad(Vec2::splat(0.65)))
        .unwrap();
    let placements = [(-0.5, -0.6), (0.5, 0.6)];
    for (x, angle) in placements {
        let transform = Mat4::from_translation(Vec3::X * x) * Mat4::from_rotation_x(angle);
        rig.scene
            .add_node(crate::Node::new(mesh, mat).with_transform(transform));
    }
    let frame = rig.next_bake();
    rig.submit(frame, true);
    let mut colors = Vec::new();
    for ((_, angle), x) in placements.into_iter().zip([8, 24]) {
        let normal = Mat4::from_rotation_x(angle).transform_vector3(Vec3::Z);
        let expected = rig.baked().sh.irradiance(normal).extend(1.0).to_array();
        let actual = read_half_pixel(
            &rig.gpu,
            rig.target.texture(),
            wgpu::Origin3d { x, y: 16, z: 0 },
        );
        near(expected, actual);
        colors.push(actual);
    }
    assert!(colors[0][1] > colors[1][1] + 0.3);
}

#[test]
fn bake_checks_pass_and_upload_grants_without_losing_the_source() {
    let limits = SessionLimits {
        max_passes: 11,
        max_uses: 33,
        ..Default::default()
    };
    let Some(mut rig) = Rig::new(2 << 20, limits, true) else {
        return;
    };
    rig.environment();
    let deadline = Instant::now() + WAIT;
    while rig.resident().is_none() {
        let frame = rig.encode();
        assert_eq!(frame.stats.environment_bakes, 0);
        rig.submit(frame, true);
        assert!(Instant::now() < deadline);
    }
    assert!(rig.renderer.environment.is_none());
    assert_eq!(rig.renderer.take_errors().len(), 1);
    assert_eq!(rig.renderer.streaming_stats().unwrap().device.gpu, 2736);

    let limits = SessionLimits {
        max_passes: 12,
        max_uses: 33,
        ..Default::default()
    };
    let Some(mut rig) = Rig::new(2 << 20, limits, true) else {
        return;
    };
    rig.environment();
    rig.renderer.set_stream_upload_allowance(Some(4096));
    let deadline = Instant::now() + WAIT;
    while rig.resident().is_none() {
        let frame = rig.encode();
        assert_eq!(frame.stats.environment_bakes, 0);
        rig.submit(frame, true);
        assert!(Instant::now() < deadline);
    }
    assert_eq!(rig.renderer.take_errors().len(), 1);
    assert_eq!(rig.renderer.streaming_stats().unwrap().device.gpu, 2736);
    rig.renderer.set_stream_upload_allowance(Some(16 << 10));
    let frame = rig.next_bake();
    rig.submit(frame, true);
    assert_eq!(rig.baked_base(), 2);
}

#[test]
fn hdr_preview_preserves_signed_and_extended_range_in_real_float_target() {
    let Some(mut rig) = Rig::new(2 << 20, SessionLimits::default(), false) else {
        return;
    };
    rig.scene.add_cooked_preview(&rig.instance, 0).unwrap();
    rig.renderer
        .request_texture_base(&rig.scene, rig.texture, Some(2))
        .unwrap();
    let deadline = Instant::now() + WAIT;
    loop {
        let frame = rig.encode();
        rig.submit(frame, true);
        if rig
            .resident()
            .is_some_and(|image| image.visible_use && image.source_base == 2)
        {
            break;
        }
        assert!(Instant::now() < deadline);
        std::thread::park_timeout(Duration::from_millis(2));
    }
    near(
        TAIL,
        read_half_pixel(
            &rig.gpu,
            rig.target.texture(),
            wgpu::Origin3d { x: 16, y: 16, z: 0 },
        ),
    );
    assert!(rig.renderer.take_errors().is_empty());
}

#[test]
fn unfilterable_cook_interpolates_the_actual_resident_mips() {
    let Some(mut rig) = Rig::with_width(2 << 20, SessionLimits::default(), true, 96) else {
        return;
    };
    rig.environment();
    for source_base in (0..=2).rev() {
        let frame = rig.next_bake();
        rig.submit(frame, true);
        assert_eq!(rig.baked_base(), source_base);
    }
    let lod = (96.0f32 / 64.0).log2();
    let expected =
        std::array::from_fn(|channel| DETAIL[channel] + (MIDDLE[channel] - DETAIL[channel]) * lod);
    near(
        expected,
        read_half_pixel(
            &rig.gpu,
            &rig.baked()._textures[0],
            wgpu::Origin3d { x: 8, y: 8, z: 1 },
        ),
    );
}

#[test]
fn replacement_rechecks_scene_and_derived_reads_survive_source_eviction() {
    let Some(mut rig) = Rig::new(2 << 20, SessionLimits::default(), true) else {
        return;
    };
    rig.environment();
    let tail = rig.next_bake();
    rig.submit(tail, true);
    let old = rig.baked().id;
    let first_handle = rig.texture;
    let second = rig.scene.add_cooked(&rig.asset).unwrap();
    rig.renderer.bind_cooked(&rig.scene, &second).unwrap();
    rig.texture = second.textures()[0];
    rig.environment();
    let replacement = rig.next_bake();
    assert_eq!(rig.baked().id, old);
    assert!(
        rig.renderer
            .resident_info(&rig.scene, first_handle)
            .unwrap()
            .requested_base
            .is_none()
    );

    // A plan baked at the previous cube size cannot pass host admission.
    let mut environment = *rig.scene.environment().unwrap();
    environment.cube_size = 32;
    assert!(rig.scene.set_environment(Some(environment)));
    assert!(rig.renderer.take_stream_receipt(&rig.scene).is_err());
    drop(replacement);
    rig.uploads.discard();
    assert_eq!(rig.baked().id, old);
    assert!(
        rig.renderer
            .cooked_environment
            .as_ref()
            .unwrap()
            .pending
            .is_none()
    );
    let replacement = rig.next_bake();
    rig.submit(replacement, true);
    let new = rig.baked().id;
    assert_ne!(new, old);
    assert_eq!(rig.baked().cube_size, 32);
    let SourceKey::Cooked(key) = &rig.baked().source else {
        panic!("ordinary bake")
    };
    assert_eq!(key.handle, rig.scene.resolve(rig.texture).unwrap());

    assert!(rig.renderer.trim_streaming(0) > 0);
    assert!(rig.resident().is_none());
    let frame = rig.encode();
    assert_eq!(frame.stats.environment_bakes, 0);
    rig.submit(frame, true);
    assert_eq!(rig.baked().id, new);
    near(
        TAIL,
        read_half_pixel(
            &rig.gpu,
            rig.target.texture(),
            wgpu::Origin3d { x: 16, y: 16, z: 0 },
        ),
    );
    assert!(rig.renderer.take_errors().is_empty());
}

#[test]
fn trim_rejects_the_unflushed_receipt_of_an_unadmitted_bake() {
    let Some(mut rig) = Rig::new(2 << 20, SessionLimits::default(), true) else {
        return;
    };
    rig.environment();
    let dropped = rig.next_bake();
    assert!(
        rig.renderer
            .cooked_environment
            .as_ref()
            .unwrap()
            .pending
            .is_some()
    );
    assert!(rig.renderer.streaming_stats().unwrap().device.staging > 0);
    rig.renderer.trim();
    assert!(rig.renderer.take_stream_receipt(&rig.scene).is_err());
    drop(dropped);
    rig.uploads.discard();
    assert!(rig.renderer.environment.is_none());
    assert!(rig.renderer.cooked_environment.is_none());

    let retry = rig.next_bake();
    rig.submit(retry, true);
    assert_eq!(rig.baked_base(), 2);
    assert_eq!(rig.renderer.streaming_stats().unwrap().device.staging, 0);
    assert!(rig.gpu.errors().take().is_empty());
}

#[test]
fn pressure_keeps_the_accepted_bundle_and_missing_sh_stays_idle() {
    let Some(mut rig) = Rig::new(72 << 10, SessionLimits::default(), true) else {
        return;
    };
    rig.environment();
    let first = rig.next_bake();
    rig.submit(first, true);
    assert_eq!(rig.baked_base(), 2);
    let old = rig.baked().id;
    let deadline = Instant::now() + WAIT;
    loop {
        let frame = rig.encode();
        assert_eq!(frame.stats.environment_bakes, 0);
        rig.submit(frame, true);
        assert_eq!(rig.baked().id, old);
        if rig.resident().is_some_and(|image| image.source_base == 1) {
            break;
        }
        assert!(Instant::now() < deadline);
        std::thread::park_timeout(Duration::from_millis(2));
    }
    let errors = rig.renderer.take_errors();
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert!(errors[0].to_string().contains("bake admission"));
    assert_eq!(rig.renderer.streaming_stats().unwrap().device.staging, 0);
    near(
        TAIL,
        read_half_pixel(
            &rig.gpu,
            rig.target.texture(),
            wgpu::Origin3d { x: 16, y: 16, z: 0 },
        ),
    );

    let Some(mut missing) = Rig::new(2 << 20, SessionLimits::default(), false) else {
        return;
    };
    missing.environment();
    for _ in 0..3 {
        let frame = missing.encode();
        assert_eq!(frame.stats.environment_bakes, 0);
        missing.submit(frame, true);
        assert!(missing.renderer.environment.is_none());
    }
    assert!(missing.resident().is_none());
    assert_eq!(missing.renderer.take_errors().len(), 1);
    let service = missing
        .renderer
        .service_streaming(&missing.scene, 32, 1 << 20);
    assert!(!service.changed && !service.more);
}
