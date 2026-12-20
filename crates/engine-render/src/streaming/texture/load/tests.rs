#![cfg(test)]

use std::io;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::time::{Duration, Instant};

use engine_core::glam::{Mat4, Vec3};
use engine_core::{AlphaMode, Color, ImageData, ModelData, PixelFormat, primitives};

use super::*;
use crate::scene::cooked::CookedMaterialKind;
use crate::streaming::codec::{Decode, Sampling, TextureEncoding, TextureFormat};
use crate::streaming::ktx2;
use crate::streaming::manifest::{
    MagFilter, MaterialBindings, MinFilter, Sampler, SourcePrecision, TextureBinding, TextureRole,
    Transfer, WrapMode,
};
use crate::streaming::session::{SessionLimits, StreamSession};
use crate::streaming::texture::TextureRuntime;
use crate::streaming::{
    DrainReport, Event, MemorySource, Pack, PackError, PackLimits, PackWriter, Source, StreamHub,
    StreamLimits,
};
use crate::{BlendMode, CullMode, Material, ResourceRetention, SceneError, TextureOptions};

const KEY: AssetKey = AssetKey {
    asset: 71,
    revision: 3,
};
const SOURCE: SourceId = SourceId {
    namespace: 19,
    version: 5,
};
const TIMEOUT: Duration = Duration::from_secs(5);
const CEILING: u64 = 4096;
const PACK_LIMITS: PackLimits = PackLimits {
    max_entries: 32,
    max_dependencies: 0,
    max_directory_bytes: 4096,
    max_page_bytes: CEILING,
    max_decoded_bytes: 32 * 1024,
    max_dependency_depth: 8,
};

fn fixture(scene: bool, bad_primitive: bool) -> Arc<[u8]> {
    let limits = manifest::Limits::default();
    let roles = if scene {
        vec![
            (
                TextureRole::BaseColor,
                TextureFormat::Rgba8UnormSrgb,
                Decode::Direct,
            ),
            (TextureRole::Orm, TextureFormat::Rgba8Unorm, Decode::Direct),
            (
                TextureRole::Normal,
                TextureFormat::Rgba8Unorm,
                Decode::NormalXyzUnorm,
            ),
            (
                TextureRole::Emissive,
                TextureFormat::Rgba8UnormSrgb,
                Decode::Direct,
            ),
        ]
    } else {
        vec![
            (
                TextureRole::Height,
                TextureFormat::Rg8Unorm,
                Decode::HeightU16Rg8,
            ),
            (
                TextureRole::EnvironmentHdr,
                TextureFormat::Rgba16Float,
                Decode::Direct,
            ),
            (
                TextureRole::Roughness,
                TextureFormat::R8Unorm,
                Decode::ScalarRed,
            ),
        ]
    };
    let mut textures = Vec::new();
    let mut blobs = Vec::new();
    for (index, (role, format, decode)) in roles.into_iter().enumerate() {
        let bpp = match format {
            TextureFormat::R8Unorm => 1,
            TextureFormat::Rg8Unorm => 2,
            TextureFormat::Rgba16Float => 8,
            _ => 4,
        };
        let blob = ktx2::write(format, 1, 1, &[&[0xff; 8][..bpp]], limits.ktx2).unwrap();
        let fallback = TextureVariant {
            key: KEY.variant(index as u32),
            encoding: TextureEncoding::native(
                format,
                decode,
                if decode == Decode::HeightU16Rg8 {
                    Sampling::TexelLoad
                } else {
                    Sampling::Filtering
                },
            ),
            blob_len: blob.len() as u64,
            base_dimensions: [1, 1],
            tail_base: 0,
        };
        let transfer = if format == TextureFormat::Rgba8UnormSrgb {
            Transfer::Srgb
        } else {
            Transfer::Linear
        };
        textures.push(CookedTexture {
            name: Some(format!("{role:?}")),
            role,
            transfer,
            source_precision: match role {
                TextureRole::Height => SourcePrecision::Unorm(16),
                TextureRole::EnvironmentHdr => SourcePrecision::Float(16),
                _ => SourcePrecision::Unorm(8),
            },
            source_dimensions: [1, 1],
            target_dimensions: [1, 1],
            has_alpha: role == TextureRole::BaseColor,
            alpha_cutoff: None,
            exact_height: role == TextureRole::Height,
            signed_hdr: role == TextureRole::EnvironmentHdr,
            environment_sh: None,
            preferred: Vec::new(),
            fallback,
        });
        blobs.push(blob);
    }
    // Source content may describe an independently unusable variant.
    // Missing this prefix cannot invalidate geometry or other variants.
    let mut future = textures[0].fallback;
    future.key = KEY.variant(90);
    future.encoding.codec = 90;
    textures[0].preferred.push(future);

    let mut materials = Vec::new();
    let geometry_page = scene.then(|| {
        let factors = MaterialDesc {
            alpha_mode: AlphaMode::Blend,
            double_sided: true,
            normal_scale: 0.32,
            emissive: Color::rgb(0.5, 0.2, 0.3),
            name: Some("paint".to_string()),
            ..MaterialDesc::default()
        };
        let sampler = Sampler {
            wrap_s: WrapMode::MirroredRepeat,
            mag_filter: Some(MagFilter::Nearest),
            ..Sampler::default()
        };
        let binding = |texture| {
            Some(TextureBinding {
                texture,
                tex_coord: 0,
                sampler,
            })
        };
        materials.push(manifest::Material {
            source_index: Some(17),
            factors: factors.clone(),
            bindings: MaterialBindings {
                base_color: binding(0),
                metallic_roughness: binding(1),
                normal: binding(2),
                occlusion: Some(TextureBinding {
                    texture: 1,
                    tex_coord: 0,
                    sampler: Sampler {
                        min_filter: Some(MinFilter::NearestMipmapLinear),
                        wrap_t: WrapMode::ClampToEdge,
                        ..Sampler::default()
                    },
                }),
                emissive: binding(3),
            },
        });
        materials.push(manifest::Material {
            source_index: None,
            factors: MaterialDesc::default(),
            bindings: MaterialBindings::default(),
        });

        let mut tangent = primitives::triangle();
        let stride = tangent.layout.stride as usize;
        tangent.vertex_data = tangent
            .vertex_data
            .chunks_exact(stride)
            .flat_map(|vertex| {
                vertex.iter().copied().chain(
                    [1.0f32, 0.0, 0.0, 1.0]
                        .into_iter()
                        .flat_map(f32::to_ne_bytes),
                )
            })
            .collect();
        tangent.layout.attributes.push(VertexAttribute {
            semantic: engine_core::VertexSemantic::Tangent,
            format: engine_core::VertexFormat::Float32x4,
            offset: tangent.layout.stride,
            shader_location: engine_core::mesh::LOCATION_TANGENT,
        });
        tangent.layout.stride += 16;
        let mesh = Arc::new(tangent);
        let model = ModelData {
            primitives: vec![
                ModelPrimitive {
                    mesh: mesh.clone(),
                    material: Some(if bad_primitive { 2 } else { 0 }),
                    transform: Mat4::from_translation(Vec3::new(4.0, 0.0, 1.0)),
                    name: Some("x".repeat(1000)),
                },
                ModelPrimitive {
                    mesh: mesh.clone(),
                    material: Some(1),
                    transform: Mat4::IDENTITY,
                    name: None,
                },
                ModelPrimitive {
                    mesh,
                    material: None,
                    transform: Mat4::IDENTITY,
                    name: None,
                },
            ],
            materials: vec![factors, MaterialDesc::default(), MaterialDesc::default()],
            images: Vec::new(),
        };
        Geometry::from_model(&model, limits)
            .unwrap()
            .encode_page(KEY, limits)
            .unwrap()
    });
    let manifest = AssetManifest {
        key: KEY,
        geometry: geometry_page.as_ref().map(|(reference, _)| *reference),
        materials,
        textures,
    };
    let manifest_page = manifest.encode_page(limits).unwrap();
    let specs: Vec<_> = blobs
        .iter()
        .zip(&manifest.textures)
        .map(|(blob, texture)| {
            ktx2::File::parse(blob, limits.ktx2)
                .unwrap()
                .pack_pages(texture.fallback.key)
                .unwrap()
        })
        .collect();
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let path = std::env::temp_dir().join(format!(
        "w3d-asset-d1-{}-{}.pack",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let mut writer = PackWriter::new(PackLimits::default());
    manifest_page.push_to(&mut writer).unwrap();
    if let Some((_, page)) = &geometry_page {
        page.push_to(&mut writer).unwrap();
    }
    for (blob, pages) in blobs.iter().zip(&specs) {
        writer.push_blob(blob, pages).unwrap();
    }
    writer.finish(&path).unwrap();
    let result = std::fs::read(&path).unwrap();
    std::fs::remove_file(path).unwrap();
    result.into()
}

fn key() -> ResourceKey {
    ResourceKey {
        source: SOURCE,
        key: KEY.manifest_key(),
    }
}

fn caps() -> Cost {
    Cost {
        cpu: 4 << 20,
        gpu: 4096,
        staging: 4096,
        slots: 16,
    }
}

struct TestHost {
    hub: StreamHub,
    consumer: Consumer,
    runtime: TextureRuntime,
    wake: Receiver<()>,
}

impl TestHost {
    fn new(ceiling: u64, max_deliveries: u32) -> Self {
        let global = Budget::new(caps());
        let device = Budget::new(caps());
        let hub = StreamHub::new(
            global.clone(),
            StreamLimits {
                max_root_bytes: 768,
                max_page_bytes: CEILING,
                max_cached_pages: 0,
                max_deliveries,
                max_deliveries_per_consumer: 1,
                ..StreamLimits::default()
            },
        )
        .unwrap();
        let owner = StreamSession::new(
            hub.subscribe(Arc::new(|| {})).unwrap(),
            device.clone(),
            SessionLimits::default(),
        )
        .unwrap()
        .owner();
        let (notify, wake) = mpsc::channel();
        let consumer = hub
            .subscribe(Arc::new(move || {
                let _ = notify.send(());
            }))
            .unwrap();
        let runtime = TextureRuntime::with_formats(
            owner,
            7,
            (global, device),
            DeviceFormats::guaranteed(manifest::GpuCaps {
                adapter_features: wgpu::Features::empty(),
                device_features: wgpu::Features::empty(),
                max_texture_dimension_2d: 4096,
            }),
            TextureLimits::default(),
            ceiling,
        )
        .unwrap();
        Self {
            hub,
            consumer,
            runtime,
            wake,
        }
    }

    fn open(&mut self, source: Arc<dyn Source>) {
        self.hub.open(source, PACK_LIMITS).unwrap();
    }

    fn open_ready(&mut self, data: Arc<[u8]>) {
        self.open(Arc::new(MemorySource::new(SOURCE, data)));
        self.await_open();
    }

    fn await_open(&mut self) {
        self.with_progress(|host| {
            let mut ready = false;
            host.consumer.drain_mixed(1, 0, |event| {
                if let Event::Open { source, result } = event {
                    assert_eq!(source, SOURCE);
                    result.unwrap();
                    ready = true;
                }
            });
            ready.then_some(())
        });
    }

    fn request(&mut self, scene: &Scene) -> AssetTicket {
        self.runtime
            .request_cooked(&self.consumer, scene, SOURCE, KEY)
            .unwrap()
    }

    fn pump(&mut self, bytes: u64) -> DrainReport {
        let runtime = &mut self.runtime;
        let report = self.consumer.drain_mixed(1, bytes, |event| {
            if let Event::Page {
                request,
                target,
                key,
                result,
            } = event
            {
                runtime.deliver(&self.consumer, request, target, key, result);
            }
        });
        runtime.advance(&self.consumer, 1);
        runtime.refresh_waits(&self.consumer);
        report
    }

    fn with_progress<T>(&mut self, mut attempt: impl FnMut(&mut Self) -> Option<T>) -> T {
        let deadline = Instant::now() + TIMEOUT;
        loop {
            if let Some(result) = attempt(self) {
                return result;
            }
            if self.runtime.runnable() {
                assert!(Instant::now() < deadline, "asset work did not settle");
                continue;
            }
            self.wake
                .recv_timeout(deadline.saturating_duration_since(Instant::now()))
                .unwrap();
        }
    }

    fn take(&mut self, ticket: AssetTicket) -> Result<CookedAsset, CookedError> {
        self.with_progress(|host| {
            host.pump(CEILING);
            host.runtime.take_cooked(ticket).transpose()
        })
    }
}

pub(crate) fn test_mesh_asset() -> (CookedAsset, Budget, Budget) {
    let mut host = TestHost::new(CEILING, 2);
    host.open_ready(fixture(true, false));
    let ticket = host.request(&Scene::new());
    let asset = host.take(ticket).unwrap();
    let global = host.consumer.budget();
    let retained = asset.0.retained.clone();
    drop(host);
    let deadline = Instant::now() + TIMEOUT;
    while global.used().cpu != retained.used().cpu {
        assert!(
            Instant::now() < deadline,
            "cooked fixture worker did not retire"
        );
        std::thread::sleep(Duration::from_millis(1));
    }
    (asset, global, retained)
}

#[test]
fn pack_only_scene_shares_geometry_and_preserves_five_binding_identities() {
    let mut host = TestHost::new(CEILING, 2);
    host.open_ready(fixture(true, false));
    let before = host.hub.stats();
    let mut scene = Scene::new();
    let ticket = host.request(&scene);
    assert!(host.runtime.take_cooked(ticket).unwrap().is_none());
    let asset = host.take(ticket).unwrap();
    let after = host.hub.stats();
    assert_eq!(after.successful_reads - before.successful_reads, 2);
    let geometry = asset.manifest().geometry.unwrap();
    let manifest_bytes = host.consumer.entry(key()).unwrap().stored;
    assert_eq!(
        after.read_bytes - before.read_bytes,
        manifest_bytes + geometry.bytes
    );
    assert!(geometry.bytes > host.consumer.limits().max_root_bytes);
    assert!(matches!(
        host.runtime.take_cooked(ticket),
        Err(CookedError::StaleTicket)
    ));
    let instance = scene.add_cooked(&asset).unwrap();
    assert_eq!(instance.meshes().len(), 1);
    assert_eq!(instance.materials().len(), 2);
    assert_eq!(instance.nodes().len(), 3);
    let a = scene.node(instance.nodes()[0].handle()).unwrap();
    let b = scene.node(instance.nodes()[1].handle()).unwrap();
    let c = scene.node(instance.nodes()[2].handle()).unwrap();
    assert_eq!((a.mesh, a.mesh), (b.mesh, c.mesh));
    assert_ne!(b.material, c.material);
    assert_eq!(
        a.transform,
        Mat4::from_translation(Vec3::new(4.0, 0.0, 1.0))
    );
    assert_eq!(a.tint, Color::WHITE);
    let material = scene.material(a.material).unwrap();
    assert_eq!(material.render_state.cull, CullMode::None);
    assert_eq!(material.render_state.blend, BlendMode::AlphaBlend);
    let params: PbrParams = bytemuck::pod_read_unaligned(&material.params);
    assert_eq!(params.normal_scale, 0.32);
    let mesh = scene.mesh(a.mesh).unwrap();
    assert!(
        mesh.layout
            .attributes
            .iter()
            .any(|attr| attr.semantic == engine_core::VertexSemantic::Tangent)
    );
    let CookedMaterialKind::Pbr(slots) = scene.cooked_material(a.material).unwrap().kind else {
        panic!("cooked PBR expected")
    };
    let bound = slots.map(Option::unwrap);
    assert_eq!(bound[4].texture, instance.textures()[3]);
    assert_eq!(bound[1].texture, bound[3].texture);
    assert_ne!(bound[1].sampler, bound[3].sampler);
    assert_eq!(scene.cooked_install(&instance).unwrap().key(), KEY);
    for (index, texture) in instance.textures().iter().enumerate() {
        let info = scene.texture_info(texture.handle()).unwrap();
        assert_eq!((info.width, info.height, info.mip_level_count), (1, 1, 1));
        assert!(!info.options.mipmaps);
        let placeholder = scene.texture(texture.handle()).unwrap();
        assert_eq!(
            placeholder.pixels,
            if index == 2 {
                [128, 128, 255, 255]
            } else {
                [255; 4]
            }
        );
        let binding = scene.cooked_texture(texture.handle()).unwrap();
        assert_eq!(binding.index, index as u32);
        assert!(binding.revision > 0);
    }
    assert_eq!(scene.cooked_uv_spans(a.mesh), Some([1.0, 1.0]));
    let mesh_charge = scene.cooked.as_ref().unwrap().mesh_charge(a.mesh).unwrap();
    assert!(Arc::ptr_eq(&mesh_charge, asset.geometry_charge().unwrap()));
    assert_eq!(host.hub.stats().cached_pages, 0);
}

#[test]
fn edited_and_reused_scene_handles_survive_removal_of_their_former_install() {
    let mut host = TestHost::new(CEILING, 2);
    host.open_ready(fixture(true, false));
    let mut scene = Scene::new();
    let ticket = host.request(&scene);
    let asset = host.take(ticket).unwrap();
    let mut foreign = Scene::new();
    foreign.set_retention(ResourceRetention::ReleaseAfterUpload);
    let revision = foreign.revision();
    assert!(matches!(
        foreign.add_cooked(&asset),
        Err(CookedError::StaleTarget)
    ));
    assert_eq!(foreign.revision(), revision);
    let instance = scene.add_cooked(&asset).unwrap();
    assert!(matches!(
        foreign.remove_cooked(&instance),
        Err(CookedError::Scene(SceneError::ForeignHandle))
    ));

    let material = instance.materials()[0].handle();
    let binding_revision = scene.cooked_material(material).unwrap().revision;
    scene.set_material_color(material, Color::RED).unwrap();
    assert_eq!(
        scene.cooked_material(material).unwrap().revision,
        binding_revision
    );
    scene
        .set_material(material, Material::unlit(Color::BLUE))
        .unwrap();
    assert!(scene.cooked_material(material).is_none());
    let first = instance.textures()[0].handle();
    scene
        .update_texture(first, ImageData::solid(Color::BLUE, 2, 1).unwrap())
        .unwrap();
    let replaced = instance.textures()[1].handle();
    scene.remove_texture(replaced).unwrap();
    let reused = scene
        .add_texture(
            ImageData::solid(Color::BLUE, 1, 1).unwrap(),
            TextureOptions::NEAREST,
        )
        .unwrap();
    assert_eq!(replaced.index(), reused.index());
    assert_ne!(replaced.generation(), reused.generation());
    assert!(scene.cooked_texture(first).is_none());
    assert!(scene.cooked_texture(reused).is_none());

    let mesh = instance.meshes()[0].handle();
    scene.replace_mesh(mesh, primitives::cube(1.0)).unwrap();
    assert!(scene.cooked.as_ref().unwrap().mesh_charge(mesh).is_none());
    let node = instance.nodes()[0].handle();
    scene
        .set_node_transform(node, Mat4::from_scale(Vec3::splat(2.0)))
        .unwrap();
    scene.remove_cooked(&instance).unwrap();
    assert!(scene.mesh(mesh).is_some());
    assert!(scene.material(material).is_some());
    assert!(scene.texture(first).is_some());
    assert!(scene.texture(reused).is_some());
    assert!(scene.node(node).is_some());
    assert!(scene.cooked.is_none());
    assert!(matches!(
        scene.remove_cooked(&instance),
        Err(CookedError::StaleTarget)
    ));
}

#[test]
fn standalone_previews_remain_typed_and_release_source_after_individual_removal() {
    let mut host = TestHost::new(CEILING, 2);
    host.open_ready(fixture(false, false));
    let baseline = host.consumer.budget().used();
    let mut scene = Scene::new();
    let ticket = host.request(&scene);
    let asset = host.take(ticket).unwrap();
    let instance = scene.add_cooked(&asset).unwrap();
    assert!(
        instance.meshes().is_empty()
            && instance.nodes().is_empty()
            && instance.materials().is_empty()
    );
    assert_eq!(scene.mesh_count(), 0);
    let preview = scene.add_cooked_preview(&instance, 0).unwrap();
    assert_eq!(scene.add_cooked_preview(&instance, 0).unwrap(), preview);
    let draw = scene.node(preview.handle()).unwrap();
    let (material, mesh) = (draw.material, draw.mesh);
    let CookedMaterialKind::Preview(binding) = scene.cooked_material(material).unwrap().kind else {
        panic!("scalar preview expected")
    };
    assert_eq!(binding.texture, instance.textures()[0]);
    assert_eq!(binding.sampler.wrap_s, WrapMode::ClampToEdge);
    assert_eq!(
        scene
            .texture(instance.textures()[0].handle())
            .unwrap()
            .pixels,
        [0, 0, 0, 255]
    );
    assert_eq!(
        scene
            .texture_info(instance.textures()[1].handle())
            .unwrap()
            .format,
        PixelFormat::Rgba16Float
    );
    assert_eq!(
        scene
            .texture_info(instance.textures()[2].handle())
            .unwrap()
            .format,
        PixelFormat::R8Unorm
    );
    assert!(matches!(
        scene.add_cooked_preview(&instance, 99),
        Err(CookedError::StaleTarget)
    ));

    let upload_hold = scene.cooked.as_ref().unwrap().mesh_charge(mesh).unwrap();
    drop(asset);
    assert!(matches!(
        host.hub.forget_source(SOURCE),
        Err(StreamError::Backpressure)
    ));
    for texture in instance.textures() {
        scene.remove_texture(texture.handle()).unwrap();
    }
    scene.remove_node(preview.handle()).unwrap();
    scene.remove_material(material).unwrap();
    scene.remove_mesh(mesh).unwrap();
    assert!(scene.cooked.is_none());
    drop(instance);
    assert!(host.consumer.budget().used().cpu > baseline.cpu);
    drop(upload_hold);
    assert_eq!(host.consumer.budget().used(), baseline);
    assert!(host.hub.forget_source(SOURCE).unwrap());
}

#[test]
fn invalid_geometry_is_terminal_and_releases_all_detached_bytes() {
    let mut host = TestHost::new(CEILING, 2);
    host.open_ready(fixture(true, true));
    let baseline = host.consumer.budget().used();
    let scene = Scene::new();
    let ticket = host.request(&scene);
    assert!(matches!(
        host.take(ticket),
        Err(CookedError::Manifest(manifest::Error::Invalid(
            "primitive material reference"
        )))
    ));
    assert!(matches!(
        host.runtime.take_cooked(ticket),
        Err(CookedError::StaleTicket)
    ));
    assert_eq!(host.consumer.budget().used(), baseline);
    assert!(host.hub.forget_source(SOURCE).unwrap());
}

#[test]
fn permanent_service_ceiling_and_nonroot_capacity_refuse_before_geometry_io() {
    let data = fixture(true, false);
    for (ceiling, deliveries) in [(768, 2), (CEILING, 1)] {
        let mut host = TestHost::new(ceiling, deliveries);
        host.open_ready(data.clone());
        let reads = host.hub.stats().successful_reads;
        let ticket = host.request(&Scene::new());
        assert!(matches!(host.take(ticket), Err(CookedError::TooLarge(_))));
        assert_eq!(host.hub.stats().successful_reads - reads, 1);
        assert!(host.hub.forget_source(SOURCE).unwrap());
    }
}

#[test]
fn temporarily_small_grant_preserves_ready_geometry_until_a_sufficient_drain() {
    let mut host = TestHost::new(CEILING, 2);
    host.open_ready(fixture(true, false));
    let scene = Scene::new();
    let ticket = host.request(&scene);
    let expected = host.with_progress(|host| {
        let report = host.pump(768);
        report.next_required
    });
    assert!(expected > 768);
    assert!(host.runtime.take_cooked(ticket).unwrap().is_none());
    assert_eq!(
        host.take(ticket)
            .unwrap()
            .manifest()
            .geometry
            .unwrap()
            .bytes,
        expected
    );
}

#[test]
fn wrong_delivery_stamps_and_source_identity_cannot_consume_a_ticket() {
    let data = fixture(false, false);
    let mut first = TestHost::new(CEILING, 2);
    let mut second = TestHost::new(CEILING, 2);
    first.open_ready(data.clone());
    second.open_ready(data);
    let scene = Scene::new();
    let ticket = first.request(&scene);
    assert!(matches!(
        second.runtime.take_cooked(ticket),
        Err(CookedError::WrongOwner)
    ));
    first.runtime.advance(&first.consumer, 1);
    first.runtime.refresh_waits(&first.consumer);
    let (&request, &expected) = first.runtime.loads.pending.iter().next().unwrap();
    let stamp = expected.stamp;
    for changed in [
        TargetStamp {
            scene_id: stamp.scene_id + 1,
            ..stamp
        },
        TargetStamp {
            slot: stamp.slot + 1,
            ..stamp
        },
        TargetStamp {
            generation: stamp.generation + 1,
            ..stamp
        },
        TargetStamp {
            logical_revision: stamp.logical_revision + 1,
            ..stamp
        },
        TargetStamp {
            device_generation: stamp.device_generation + 1,
            ..stamp
        },
        TargetStamp {
            request_epoch: stamp.request_epoch + 1,
            ..stamp
        },
    ] {
        first.runtime.deliver(
            &first.consumer,
            request,
            changed,
            key(),
            Err(StreamError::Closed),
        );
    }
    let foreign = ResourceKey {
        source: SourceId {
            version: SOURCE.version + 1,
            ..SOURCE
        },
        ..key()
    };
    first.runtime.deliver(
        &first.consumer,
        request,
        stamp,
        foreign,
        Err(StreamError::Closed),
    );
    first.runtime.deliver(
        &second.consumer,
        request,
        stamp,
        key(),
        Err(StreamError::Closed),
    );
    assert!(first.runtime.take_cooked(ticket).unwrap().is_none());
    let asset = first.take(ticket).unwrap();
    asset.check_source(&first.consumer).unwrap();
    let another_consumer = first.hub.subscribe(Arc::new(|| {})).unwrap();
    asset.check_source(&another_consumer).unwrap();
    assert!(matches!(
        asset.check_source(&second.consumer),
        Err(CookedError::UnavailableSource(SOURCE))
    ));
    first.hub.close();
    assert!(matches!(
        asset.check_source(&first.consumer),
        Err(CookedError::UnavailableSource(SOURCE))
    ));
}

#[test]
fn mixed_drain_releases_the_open_permit_before_a_queued_asset_read() {
    let mut host = TestHost::new(CEILING, 2);
    host.open(Arc::new(MemorySource::new(SOURCE, fixture(false, false))));
    host.with_progress(|host| {
        matches!(
            host.consumer.source_status(SOURCE),
            Some(SourceStatus::Ready)
        )
        .then_some(())
    });
    assert_eq!(host.hub.stats().deliveries, 1);
    let ticket = host.request(&Scene::new());
    host.runtime.advance(&host.consumer, 1);
    host.runtime.refresh_waits(&host.consumer);
    assert_eq!(host.runtime.loads.pending.len(), 1);
    assert_eq!(host.take(ticket).unwrap().key(), KEY);
}

#[test]
fn capture_pressure_waits_for_the_real_peak_and_resumes_without_new_intent() {
    let mut host = TestHost::new(CEILING, 2);
    host.open_ready(fixture(false, false));
    let budget = host.consumer.budget();
    let page = host.consumer.entry(key()).unwrap();
    let capture = manifest_capture_bytes(page.decoded, host.runtime.loads.limits.manifest).unwrap();
    let headroom = host.consumer.capture_headroom(page.decoded, true).unwrap();
    let temporary = budget
        .reserve(cpu(budget.cap().cpu
            - budget.used().cpu
            - capture
            - headroom.cpu
            + 1))
        .unwrap();
    let ticket = host.request(&Scene::new());
    assert!(!host.runtime.advance(&host.consumer, 1));
    host.runtime.refresh_waits(&host.consumer);
    assert!(!host.runtime.runnable());
    assert!(host.runtime.loads.pending.is_empty());
    assert!(host.runtime.take_cooked(ticket).unwrap().is_none());
    drop(temporary);
    assert_eq!(host.take(ticket).unwrap().key(), KEY);
}

#[test]
fn closed_source_finishes_inflight_load_on_next_service_with_no_charge() {
    let (source, seen, release) = controlled(false);
    let mut host = TestHost::new(CEILING, 2);
    host.open(source);
    host.await_open();
    let ticket = host.request(&Scene::new());
    host.with_progress(|host| {
        host.pump(CEILING);
        (!host.runtime.loads.pending.is_empty()).then_some(())
    });
    seen.recv_timeout(TIMEOUT).unwrap();
    host.hub.close();
    host.pump(CEILING);
    assert!(matches!(
        host.runtime.take_cooked(ticket),
        Err(CookedError::UnavailableSource(SOURCE))
    ));
    assert!(host.runtime.loads.pending.is_empty());
    assert_eq!(host.runtime.loads.retained.used(), Cost::default());
    release.send(()).unwrap();
}

#[test]
fn install_charge_failure_leaves_the_scene_untouched() {
    let mut scene = Scene::new();
    let (asset, _, retained) = crate::streaming::texture::test_mesh_asset();
    let blocker = retained
        .reserve(cpu(retained.cap().cpu - retained.used().cpu))
        .unwrap();
    let revision = scene.revision();
    assert!(matches!(
        scene.add_cooked(&asset),
        Err(CookedError::Scheduler(StreamError::Backpressure))
    ));
    assert!(scene.cooked.is_none());
    assert_eq!(scene.mesh_count(), 0);
    assert_eq!(scene.node_count(), 0);
    assert_eq!(scene.material_count(), 0);
    assert_eq!(scene.texture_count(), 0);
    assert_eq!(scene.revision(), revision);
    drop(blocker);
    assert!(scene.add_cooked(&asset).is_ok());
}

struct ControlledSource {
    memory: MemorySource,
    offset: u64,
    seen: Sender<()>,
    release: Mutex<Receiver<()>>,
    corrupt: bool,
}

impl Source for ControlledSource {
    fn id(&self) -> SourceId {
        SOURCE
    }
    fn len(&self) -> u64 {
        self.memory.len()
    }
    fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> io::Result<()> {
        self.memory.read_exact_at(offset, dst)?;
        if offset == self.offset {
            let _ = self.seen.send(());
            self.release
                .lock()
                .unwrap()
                .recv_timeout(TIMEOUT)
                .map_err(io::Error::other)?;
            if self.corrupt {
                dst[0] ^= 0x20;
            }
        }
        Ok(())
    }
}

fn controlled(corrupt: bool) -> (Arc<ControlledSource>, Receiver<()>, Sender<()>) {
    let memory = MemorySource::new(SOURCE, fixture(false, false));
    let pack = Pack::open(Arc::new(memory.clone()), PackLimits::default()).unwrap();
    let offset = pack.entry(KEY.manifest_key()).unwrap().offset;
    let (seen, observed) = mpsc::channel();
    let (release, gated) = mpsc::channel();
    (
        Arc::new(ControlledSource {
            memory,
            offset,
            seen,
            release: Mutex::new(gated),
            corrupt,
        }),
        observed,
        release,
    )
}

#[test]
fn cancelling_active_request_discards_it_and_releases_its_capture_before_return() {
    let (source, seen, release) = controlled(false);
    let mut host = TestHost::new(CEILING, 2);
    host.open(source);
    host.await_open();
    let scene = Scene::new();
    let ticket = host.request(&scene);
    host.with_progress(|host| {
        host.pump(CEILING);
        (!host.runtime.loads.pending.is_empty()).then_some(())
    });
    seen.recv_timeout(TIMEOUT).unwrap();
    assert!(host.runtime.loads.retained.used().cpu > 0);
    assert!(host.runtime.cancel_cooked(&host.consumer, ticket));
    assert_eq!(host.runtime.loads.retained.used(), Cost::default());
    assert!(matches!(
        host.runtime.take_cooked(ticket),
        Err(CookedError::StaleTicket)
    ));
    release.send(()).unwrap();
    let next = host.request(&scene);
    assert_ne!(next, ticket);
    host.runtime
        .invalidate_loads(&host.consumer, Some(scene.id()), 8);
    assert!(matches!(
        host.runtime.take_cooked(next),
        Err(CookedError::StaleTicket)
    ));
}

#[test]
fn corrupt_worker_page_returns_typed_checksum_failure_once() {
    let (source, seen, release) = controlled(true);
    let mut host = TestHost::new(CEILING, 2);
    host.open(source);
    host.await_open();
    let ticket = host.request(&Scene::new());
    host.with_progress(|host| {
        host.pump(CEILING);
        (!host.runtime.loads.pending.is_empty()).then_some(())
    });
    seen.recv_timeout(TIMEOUT).unwrap();
    release.send(()).unwrap();
    assert!(matches!(
        host.take(ticket),
        Err(CookedError::Scheduler(StreamError::Pack(error)))
            if matches!(&*error, PackError::PayloadChecksum(key) if *key == KEY.manifest_key())
    ));
    assert!(matches!(
        host.runtime.take_cooked(ticket),
        Err(CookedError::StaleTicket)
    ));
    assert_eq!(host.runtime.loads.retained.used(), Cost::default());
    assert!(host.hub.forget_source(SOURCE).unwrap());
}

#[path = "paged_tests.rs"]
mod paged_tests;
