#![cfg(test)]

use super::*;
use crate::streaming::geometry::GeometryCompiler;
use crate::streaming::manifest::GEOMETRY_KIND;
use crate::streaming::{Key, PageSpec, PayloadMeta};

fn pack_bytes(writer: PackWriter<'_>) -> Arc<[u8]> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let path = std::env::temp_dir().join(format!(
        "w3d-paged-load-{}-{}.pack",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    writer.finish(&path).unwrap();
    let bytes = std::fs::read(&path).unwrap();
    std::fs::remove_file(path).unwrap();
    bytes.into()
}

fn paged_fixture(textured: bool, authored: bool, missing_material: bool) -> Arc<[u8]> {
    let limits = GeometryLimits::default();
    let shared = Arc::new(primitives::triangle());
    let factors = MaterialDesc::default();
    let model = ModelData {
        primitives: vec![
            ModelPrimitive {
                mesh: shared.clone(),
                material: authored.then_some(0),
                transform: Mat4::from_translation(Vec3::X),
                name: Some("authored placement".into()),
            },
            ModelPrimitive {
                mesh: shared,
                material: None,
                transform: Mat4::from_translation(Vec3::Y),
                name: None,
            },
            ModelPrimitive {
                mesh: Arc::new(primitives::triangle()),
                material: None,
                transform: Mat4::from_translation(Vec3::Z),
                name: None,
            },
        ],
        materials: authored.then_some(factors.clone()).into_iter().collect(),
        images: Vec::new(),
    };
    let compiled = GeometryCompiler::compile(KEY, &model, &[], limits).unwrap();
    let fallback = TextureVariant {
        key: KEY.variant(0),
        encoding: TextureEncoding::native(
            TextureFormat::Rgba8UnormSrgb,
            Decode::Direct,
            Sampling::Filtering,
        ),
        blob_len: 0,
        base_dimensions: [1, 1],
        tail_base: 0,
    };
    let pixel = [1, 2, 3, 255];
    let blob = ktx2::write(
        TextureFormat::Rgba8UnormSrgb,
        1,
        1,
        &[&pixel],
        limits.manifest.ktx2,
    )
    .unwrap();
    let texture = CookedTexture {
        name: None,
        role: TextureRole::BaseColor,
        transfer: Transfer::Srgb,
        source_precision: SourcePrecision::Unorm(8),
        source_dimensions: [1, 1],
        target_dimensions: [1, 1],
        has_alpha: false,
        alpha_cutoff: None,
        exact_height: false,
        signed_hdr: false,
        environment_sh: None,
        preferred: Vec::new(),
        fallback: TextureVariant {
            blob_len: blob.len() as u64,
            ..fallback
        },
    };
    let material = manifest::Material {
        source_index: Some(0),
        factors,
        bindings: MaterialBindings {
            base_color: textured.then_some(TextureBinding {
                texture: 0,
                tex_coord: 0,
                sampler: Sampler::default(),
            }),
            ..MaterialBindings::default()
        },
    };
    let manifest = AssetManifest {
        key: KEY,
        geometry: Some(compiled.reference()),
        materials: (authored && !missing_material)
            .then_some(material)
            .into_iter()
            .collect(),
        textures: textured.then_some(texture).into_iter().collect(),
    };
    let manifest_page = manifest.encode_page(limits.manifest).unwrap();
    let pages = ktx2::File::parse(&blob, limits.manifest.ktx2)
        .unwrap()
        .pack_pages(fallback.key)
        .unwrap();
    let mut writer = PackWriter::new(PACK_LIMITS);
    manifest_page.push_to(&mut writer).unwrap();
    compiled.append_to(&mut writer).unwrap();
    if textured {
        writer.push_blob(&blob, &pages).unwrap();
    }
    pack_bytes(writer)
}

fn geometry_key(part: u32) -> Key {
    KEY.page_key(GEOMETRY_KIND, part)
}

fn geometry_address(part: u32) -> ResourceKey {
    ResourceKey {
        source: SOURCE,
        key: geometry_key(part),
    }
}

#[test]
fn paged_load_reads_only_metadata_and_accounts_for_mixed_scene_install() {
    let mut host = TestHost::new(CEILING, 2);
    host.open_ready(paged_fixture(true, true, false));
    let mut scene = Scene::new();
    let stats = host.hub.stats();
    let global = host.consumer.budget();
    let baseline = global.used();
    let retained = host.runtime.loads.retained.clone();
    let ticket = host.request(&scene);
    let asset = host.take(ticket).unwrap();
    let index = asset.geometry_index().unwrap();
    assert!(asset.is_paged());
    assert!(asset.geometry().is_none());
    assert_eq!(index.meshes().len(), 2);
    assert_eq!(index.pages().len(), 2);
    assert_eq!(
        host.hub.stats().successful_reads - stats.successful_reads,
        2
    );
    assert_eq!(
        host.hub.stats().read_bytes - stats.read_bytes,
        host.consumer.entry(key()).unwrap().stored
            + host.consumer.entry(geometry_address(0)).unwrap().stored
    );
    assert_eq!(host.hub.stats().cached_pages, 0);
    assert_eq!(global.used().cpu - baseline.cpu, retained.used().cpu);
    assert_eq!(
        asset.geometry_charge().unwrap().bytes(),
        index.retained_bytes() + INDEX_CHARGE_OVERHEAD
    );
    assert_eq!(
        asset.geometry_upload_bytes(),
        4 + 2 * size_of::<PbrParams>() as u64
    );

    let instance = scene.add_cooked(&asset).unwrap();
    for (index_in_asset, handle) in instance.meshes().iter().enumerate() {
        let handle = handle.handle();
        let info = &index.meshes()[index_in_asset];
        assert!(scene.mesh(handle).is_none());
        assert_eq!(scene.mesh_info(handle), Some(&info.info));
        assert_eq!(scene.cooked_uv_spans(handle), info.uv_span);
        let (owner, ordinal) = scene.paged_mesh(handle).unwrap();
        assert!(Arc::ptr_eq(&asset.0, &owner.0));
        assert_eq!(ordinal as usize, index_in_asset);
    }
    assert_eq!(instance.textures().len(), 1);
    assert_eq!(instance.materials().len(), 1);
    assert_eq!(scene.material_count(), 2);
    for (handle, placement) in instance.nodes().iter().zip(index.primitives()) {
        let node = scene.node(handle.handle()).unwrap();
        assert_eq!(node.transform, placement.transform);
        assert_eq!(
            node.mesh,
            instance.meshes()[placement.mesh as usize].handle()
        );
        if placement.material.is_some() {
            assert_eq!(node.material, instance.materials()[0].handle());
            let CookedMaterialKind::Pbr(bindings) =
                scene.cooked_material(node.material).unwrap().kind
            else {
                panic!("expected PBR");
            };
            assert_eq!(bindings[0].unwrap().texture, instance.textures()[0]);
        } else {
            assert_ne!(node.material, instance.materials()[0].handle());
        }
    }
    assert!(matches!(
        scene.add_cooked_preview(&instance, 0),
        Err(CookedError::StaleTarget)
    ));
    drop(asset);
    assert!(retained.used().cpu > 0);
    scene.remove_cooked(&instance).unwrap();
    drop(instance);
    assert_eq!(retained.used(), Cost::default());
    assert_eq!(global.used(), baseline);
}

#[test]
fn paged_geometry_only_default_and_mesh_replacement_follow_scene_ownership() {
    let mut host = TestHost::new(CEILING, 2);
    host.open_ready(paged_fixture(false, false, false));
    let mut scene = Scene::new();
    let ticket = host.request(&scene);
    let asset = host.take(ticket).unwrap();
    assert_eq!(asset.geometry_upload_bytes(), size_of::<PbrParams>() as u64);

    scene.set_retention(ResourceRetention::ReleaseAfterUpload);
    let revision = scene.revision();
    assert!(matches!(
        scene.add_cooked(&asset),
        Err(CookedError::StaleTarget)
    ));
    assert_eq!(scene.revision(), revision);
    scene.set_retention(ResourceRetention::KeepCpuCopies);
    let instance = scene.add_cooked(&asset).unwrap();
    assert!(instance.textures().is_empty());
    assert!(instance.materials().is_empty());
    assert_eq!(scene.material_count(), 1);
    assert_eq!(instance.nodes().len(), 3);

    let replaced = instance.meshes()[0].handle();
    let removed = instance.meshes()[1].handle();
    scene
        .replace_mesh(replaced, primitives::triangle())
        .unwrap();
    assert!(scene.paged_mesh(replaced).is_none());
    assert!(scene.paged_mesh(removed).is_some());
    scene.remove_mesh(removed).unwrap();
    let reused = scene.add_mesh(primitives::triangle()).unwrap();
    assert_eq!(reused.index(), removed.index());
    assert_ne!(reused.generation(), removed.generation());
    assert!(scene.paged_mesh(reused).is_none());
    assert!(scene.paged_mesh(removed).is_none());

    scene.remove_cooked(&instance).unwrap();
    assert!(scene.mesh(replaced).is_some());
    assert!(scene.mesh(reused).is_some());
    assert_eq!(
        (
            scene.mesh_count(),
            scene.node_count(),
            scene.material_count()
        ),
        (2, 0, 0)
    );
}

#[test]
fn paged_authored_material_outside_the_manifest_fails_without_retention() {
    let mut host = TestHost::new(CEILING, 2);
    host.open_ready(paged_fixture(false, true, true));
    let baseline = host.consumer.budget().used();
    let ticket = host.request(&Scene::new());
    assert!(matches!(
        host.take(ticket),
        Err(CookedError::Manifest(manifest::Error::Invalid(
            "geometry placement material"
        )))
    ));
    assert_eq!(host.runtime.loads.retained.used(), Cost::default());
    assert_eq!(host.consumer.budget().used(), baseline);
}

#[test]
fn paged_load_preflights_every_child_directory_record_before_body_io() {
    let bytes = paged_fixture(false, true, false);
    let pack = Pack::open(
        Arc::new(MemorySource::new(SOURCE, bytes.clone())),
        PACK_LIMITS,
    )
    .unwrap();
    let parts: Vec<_> = pack
        .entries()
        .iter()
        .map(|entry| {
            let start = entry.offset as usize;
            (entry, &bytes[start..start + entry.stored as usize])
        })
        .collect();
    for add_parent in [true, false] {
        let specs: Vec<_> = parts
            .iter()
            .map(|(entry, _)| {
                let mut spec = PageSpec::whole(entry.key, entry.stored);
                spec.payload = entry.payload;
                if entry.key == geometry_key(2) {
                    if add_parent {
                        spec.parent = Some(geometry_key(0));
                    } else {
                        spec.payload = PayloadMeta::BYTES;
                    }
                }
                spec
            })
            .collect();
        let mut writer = PackWriter::new(PACK_LIMITS);
        for ((_, body), spec) in parts.iter().zip(&specs) {
            writer.push_blob(body, std::slice::from_ref(spec)).unwrap();
        }
        let mut host = TestHost::new(CEILING, 2);
        host.open_ready(pack_bytes(writer));
        let reads = host.hub.stats().successful_reads;
        let baseline = host.consumer.budget().used();
        let ticket = host.request(&Scene::new());
        assert!(matches!(
            host.take(ticket),
            Err(CookedError::Manifest(manifest::Error::Directory(key))) if key == geometry_key(2)
        ));
        assert_eq!(host.hub.stats().successful_reads - reads, 2);
        assert_eq!(host.runtime.loads.retained.used(), Cost::default());
        assert_eq!(host.consumer.budget().used(), baseline);
    }
}

#[test]
fn paged_load_intersects_host_and_geometry_bounds() {
    let bytes = paged_fixture(false, false, false);
    for limit_embedded in [false, true] {
        let mut host = TestHost::new(CEILING, 2);
        let mut policy = TextureLimits::default();
        if limit_embedded {
            policy.geometry.manifest.max_meshes = 1;
        } else {
            policy.manifest.max_meshes = 1;
        }
        host.runtime.loads.limits = policy.checked(CEILING).unwrap();
        host.open_ready(bytes.clone());
        let ticket = host.request(&Scene::new());
        assert!(matches!(
            host.take(ticket),
            Err(CookedError::Manifest(manifest::Error::Limit(
                "geometry meshes"
            )))
        ));
        assert_eq!(host.runtime.loads.retained.used(), Cost::default());
    }
    let mut host = TestHost::new(CEILING, 2);
    host.open_ready(bytes);
    let mut policy = TextureLimits::default();
    policy.geometry.max_index_bytes = host.consumer.entry(geometry_address(0)).unwrap().stored - 1;
    host.runtime.loads.limits = policy.checked(CEILING).unwrap();
    let reads = host.hub.stats().successful_reads;
    let ticket = host.request(&Scene::new());
    assert!(matches!(
        host.take(ticket),
        Err(CookedError::Manifest(manifest::Error::Limit(
            "geometry index bytes"
        )))
    ));
    assert_eq!(host.hub.stats().successful_reads - reads, 1);
}

#[test]
fn paged_capture_pressure_releases_partial_metadata_and_resumes_on_budget_relief() {
    let mut host = TestHost::new(CEILING, 2);
    host.open_ready(paged_fixture(false, false, false));
    let budget = host.consumer.budget();
    let baseline = budget.used();
    let retained = host.runtime.loads.retained.clone();
    let ticket = host.request(&Scene::new());
    assert!(!host.runtime.advance(&host.consumer, 1));
    host.runtime.refresh_waits(&host.consumer);
    host.with_progress(|host| {
        let runtime = &mut host.runtime;
        host.consumer.drain_mixed(1, CEILING, |event| {
            if let Event::Page {
                request,
                target,
                key,
                result,
            } = event
            {
                runtime.deliver(&host.consumer, request, target, key, result);
            }
        });
        (retained.used().cpu > 0 && runtime.loads.pending.is_empty()).then_some(())
    });

    let bytes = host.consumer.entry(geometry_address(0)).unwrap().stored;
    let capture =
        GeometryIndex::capture_bytes(bytes, host.runtime.loads.geometry_limits(&host.consumer))
            .unwrap()
            + INDEX_CHARGE_OVERHEAD;
    let root = bytes <= host.consumer.limits().max_root_bytes;
    let headroom = host.consumer.capture_headroom(bytes, root).unwrap();
    let temporary = budget
        .reserve(cpu(budget.cap().cpu
            - budget.used().cpu
            - capture
            - headroom.cpu
            + 1))
        .unwrap();
    let reads = host.hub.stats().successful_reads;
    assert!(!host.runtime.advance(&host.consumer, 1));
    host.runtime.refresh_waits(&host.consumer);
    assert!(!host.runtime.runnable());
    assert!(host.runtime.loads.pending.is_empty());
    assert!(host.runtime.take_cooked(ticket).unwrap().is_none());
    assert_eq!(retained.used(), Cost::default());
    assert_eq!(host.hub.stats().successful_reads, reads);

    drop(temporary);
    let asset = host.take(ticket).unwrap();
    assert!(asset.is_paged());
    assert_eq!(host.hub.stats().successful_reads - reads, 2);
    drop(asset);
    assert_eq!(budget.used(), baseline);
    assert_eq!(retained.used(), Cost::default());
}
