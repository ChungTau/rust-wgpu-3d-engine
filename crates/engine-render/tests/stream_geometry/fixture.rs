use std::fs;
use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::Duration;

use engine_core::math::{Mat4, Vec3};
use engine_core::mesh::{LOCATION_TANGENT, StandardVertex};
use engine_core::{
    AlphaMode, Indices, MaterialDesc, MeshData, ModelData, ModelPrimitive, VertexAttribute,
    VertexFormat, VertexSemantic,
};
use engine_render::streaming::geometry::{
    AuthoredLevel, CompiledGeometry, GeometryCompiler, GeometryIndex, GeometryLimits, GeometryPage,
};
use engine_render::streaming::manifest::{AssetKey, AssetManifest, Material, MaterialBindings};
use engine_render::streaming::{
    Budget, Consumer, Cost, Event, Pack, PackLimits, PackWriter, PageLease, PageSpec, Priority,
    ResourceKey, Source, SourceId, StreamHub, StreamLimits, TargetStamp,
};

pub(super) const ASSET: AssetKey = AssetKey {
    asset: 31,
    revision: 17,
};
pub(super) const SOURCE: SourceId = SourceId {
    namespace: 427,
    version: 1,
};

pub(super) struct Fixture {
    pub(super) model: ModelData,
    pub(super) manifest: AssetManifest,
    pub(super) limits: GeometryLimits,
    compiled: CompiledGeometry,
}

impl Fixture {
    pub(super) fn new() -> Self {
        let positions = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [2.0, 0.0, 0.0],
        ];
        let indexed = [0, 1, 2, 3, 4, 5];
        let mut mesh = MeshData::from_standard_vertices(
            positions
                .into_iter()
                .enumerate()
                .map(|(i, p)| {
                    StandardVertex::new(
                        p,
                        [0.0, 0.0, 1.0],
                        [i as f32 * 0.125, p[1]],
                        [1.0, i as f32 * 0.125, 0.0, 1.0],
                    )
                })
                .collect(),
            Some(Indices::U32(indexed.to_vec())),
        )
        .unwrap();
        let mut extended = Vec::new();
        for (i, record) in mesh.vertex_data.as_chunks::<48>().0.iter().enumerate() {
            extended.extend_from_slice(record);
            for value in [1.0f32, 0.0, 0.0, if i < 3 { 1.0 } else { -1.0 }] {
                extended.extend_from_slice(&value.to_ne_bytes());
            }
        }
        mesh.layout.attributes.push(VertexAttribute {
            semantic: VertexSemantic::Tangent,
            format: VertexFormat::Float32x4,
            offset: 48,
            shader_location: LOCATION_TANGENT,
        });
        mesh.layout.stride = 64;
        mesh.vertex_data = extended;
        let shared = Arc::new(mesh);
        let mut first = placement(shared.clone());
        first.material = Some(0);
        let mut second = placement(shared);
        second.material = Some(1);
        second.name = Some("shared masked placement".into());
        second.transform = Mat4::from_scale_rotation_translation(
            Vec3::new(-1.0, 2.0, 1.0),
            engine_core::math::Quat::IDENTITY,
            Vec3::new(3.0, 0.5, 1.0),
        );
        let model = ModelData {
            primitives: vec![
                first,
                second,
                placement(Arc::new(standard_triangle(Some(Indices::U16(vec![
                    2, 0, 1,
                ]))))),
                placement(Arc::new(standard_triangle(None))),
            ],
            materials: vec![
                MaterialDesc::default(),
                MaterialDesc {
                    alpha_mode: AlphaMode::Mask(0.4),
                    ..MaterialDesc::default()
                },
            ],
            images: vec![],
        };
        let mut limits = GeometryLimits::default();
        limits.max_page_bytes = 380;
        Self::build(model, limits)
    }

    pub(super) fn for_mesh(mesh: MeshData) -> Self {
        Self::build(
            ModelData {
                primitives: vec![placement(Arc::new(mesh))],
                ..ModelData::default()
            },
            GeometryLimits::default(),
        )
    }

    fn build(model: ModelData, limits: GeometryLimits) -> Self {
        Self::for_levels(model, &[], limits)
    }

    pub(super) fn for_levels(
        model: ModelData,
        levels: &[AuthoredLevel<'_>],
        limits: GeometryLimits,
    ) -> Self {
        let compiled = GeometryCompiler::compile(ASSET, &model, levels, limits).unwrap();
        let manifest = AssetManifest {
            key: ASSET,
            geometry: Some(compiled.reference()),
            materials: model
                .materials
                .iter()
                .enumerate()
                .map(|(source_index, desc)| Material {
                    source_index: Some(source_index as u32),
                    factors: desc.clone(),
                    bindings: MaterialBindings::default(),
                })
                .collect(),
            textures: vec![],
        };
        Self {
            model,
            compiled,
            manifest,
            limits,
        }
    }

    pub(super) fn packed(&self) -> Vec<u8> {
        fs::read(&write_fixture(self).0).unwrap()
    }
}

pub(super) fn vertex(x: f32, y: f32, i: usize) -> StandardVertex {
    StandardVertex::new(
        [x, y, 0.0],
        [0.0, 0.0, 1.0],
        [x * 0.125, y * 0.5],
        [1.0, 0.75, 0.5, (i % 7) as f32 / 8.0],
    )
}

pub(super) fn standard_triangle(indices: Option<Indices>) -> MeshData {
    MeshData::from_standard_vertices(
        vec![
            vertex(0.0, 0.0, 0),
            vertex(1.0, 0.0, 1),
            vertex(0.0, 1.0, 2),
        ],
        indices,
    )
    .unwrap()
}

pub(super) fn placement(mesh: Arc<MeshData>) -> ModelPrimitive {
    ModelPrimitive {
        mesh,
        material: None,
        transform: Mat4::IDENTITY,
        name: None,
    }
}

pub(super) fn verify_source(pack: &Pack, index: &GeometryIndex, model: &ModelData) {
    let mut source_meshes = Vec::new();
    for primitive in &model.primitives {
        if !source_meshes
            .iter()
            .any(|mesh| Arc::ptr_eq(mesh, &primitive.mesh))
        {
            source_meshes.push(Arc::clone(&primitive.mesh));
        }
    }
    for (mesh_id, source) in source_meshes.iter().enumerate() {
        let header = &index.meshes()[mesh_id];
        assert_eq!(header.info.layout, source.layout);
        assert_eq!(header.info.bounds, source.bounds());
        let mut source_triangles = source.triangles();
        let mut ordinal = 0;
        let mut vertex_seen = vec![false; source.vertex_count as usize];
        let stride = source.layout.stride as usize;
        for node in index.roots(mesh_id as u32).unwrap() {
            for part in index.nodes()[node as usize].parts.clone() {
                let page = GeometryPage::read(pack, index, part).unwrap();
                let info = &index.pages()[part as usize - 1];
                let source_vertices = page.source_vertices().to_vec();
                let triangles = page.source_triangles().to_vec();
                assert_eq!(page.meshlets().len(), info.meshlets as usize);
                let (upload, meshlets) = page.into_upload();
                let (vertex_bytes, index_bytes) = upload.split_at(info.vertex_bytes as usize);
                assert_eq!(index_bytes.len(), info.index_count as usize * 4);
                assert_eq!(
                    meshlets.iter().map(|m| m.index_count).sum::<u32>(),
                    info.index_count
                );
                assert_eq!(source_vertices.len(), vertex_bytes.len() / stride);
                for (record, source_id) in vertex_bytes.chunks_exact(stride).zip(&source_vertices) {
                    vertex_seen[*source_id as usize] = true;
                    let expected = &source.vertex_data[*source_id as usize * stride..][..stride];
                    assert_eq!(record, endian_words(expected));
                }
                for (elements, source_ordinal) in
                    index_bytes.as_chunks::<12>().0.iter().zip(triangles)
                {
                    assert_eq!(source_ordinal, ordinal);
                    ordinal += 1;
                    let remapped = [0, 4, 8].map(|offset| {
                        let element =
                            u32::from_le_bytes(elements[offset..offset + 4].try_into().unwrap());
                        source_vertices[element as usize]
                    });
                    assert_eq!(Some(remapped), source_triangles.next());
                }
            }
        }
        assert!(vertex_seen.iter().all(|seen| *seen));
        assert_eq!(ordinal as usize, source.triangle_count());
        assert_eq!(source_triangles.next(), None);
    }
}

pub(super) struct Probe {
    bytes: Vec<u8>,
    reads: Mutex<Vec<(u64, usize)>>,
}

impl Probe {
    pub(super) fn new(bytes: Vec<u8>) -> Self {
        Self {
            bytes,
            reads: Mutex::new(vec![]),
        }
    }

    pub(super) fn reads(&self) -> usize {
        self.reads.lock().unwrap().len()
    }

    pub(super) fn ranges(&self) -> Vec<(u64, usize)> {
        self.reads.lock().unwrap().clone()
    }
}

impl Source for Probe {
    fn id(&self) -> SourceId {
        SOURCE
    }
    fn len(&self) -> u64 {
        self.bytes.len() as u64
    }

    fn read_exact_at(&self, offset: u64, target: &mut [u8]) -> io::Result<()> {
        let start = offset as usize;
        target.copy_from_slice(
            self.bytes
                .get(start..start + target.len())
                .ok_or(io::ErrorKind::UnexpectedEof)?,
        );
        self.reads.lock().unwrap().push((offset, target.len()));
        Ok(())
    }
}

pub(super) fn open(source: Arc<dyn Source>) -> Pack {
    Pack::open(source, PackLimits::default()).unwrap()
}

pub(super) fn pack_writer<'a>() -> PackWriter<'a> {
    PackWriter::new(PackLimits::default())
}

pub(super) struct TempPath(pub(super) PathBuf);

impl TempPath {
    pub(super) fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        Self(std::env::temp_dir().join(format!(
            "w3d-geometry-{}-{}.pack",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed),
        )))
    }
}

impl Drop for TempPath {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

pub(super) fn write_fixture(fixture: &Fixture) -> TempPath {
    let path = TempPath::new();
    let manifest = fixture
        .manifest
        .encode_page(fixture.limits.manifest)
        .unwrap();
    let mut writer = pack_writer();
    manifest.push_to(&mut writer).unwrap();
    fixture.compiled.append_to(&mut writer).unwrap();
    writer.finish(&path.0).unwrap();
    path
}

pub(super) fn repack<'a>(
    fixture: &Fixture,
    part: u32,
    change: impl FnOnce(&mut Vec<u8>, &mut PageSpec<'a>),
) -> Vec<u8> {
    let mut change = Some(change);
    repack_all(fixture, |number, bytes, spec| {
        if number == part {
            change.take().unwrap()(bytes, spec);
        }
    })
}

pub(super) fn repack_all<'a>(
    fixture: &Fixture,
    mut change: impl FnMut(u32, &mut Vec<u8>, &mut PageSpec<'a>),
) -> Vec<u8> {
    let pack = open(Arc::new(Probe::new(fixture.packed())));
    let mut blobs = pack
        .entries()
        .iter()
        .map(|entry| {
            let mut bytes = vec![0; entry.stored as usize];
            pack.read_into(entry.key, &mut bytes).unwrap();
            let spec = PageSpec {
                payload: entry.payload,
                ..PageSpec::whole(entry.key, entry.stored)
            };
            (bytes, [spec])
        })
        .collect::<Vec<_>>();
    let mut writer = pack_writer();
    for (bytes, spec) in &mut blobs {
        if spec[0].key.kind == engine_render::streaming::manifest::GEOMETRY_KIND {
            change(spec[0].key.part, bytes, &mut spec[0]);
            spec[0].bytes = bytes.len() as u64;
        }
    }
    for (bytes, spec) in &blobs {
        writer.push_blob(bytes, spec).unwrap();
    }
    let path = TempPath::new();
    writer.finish(&path.0).unwrap();
    fs::read(&path.0).unwrap()
}

pub(super) fn poke(bytes: &mut [u8], at: usize, word: u32) {
    bytes[at..at + 4].copy_from_slice(&word.to_le_bytes());
}

pub(super) fn subscribe(source: Arc<dyn Source>) -> (StreamHub, Consumer, mpsc::Receiver<()>) {
    let hub = StreamHub::new(
        Budget::new(Cost {
            cpu: 32 << 20,
            slots: 1024,
            ..Cost::default()
        }),
        StreamLimits::default(),
    )
    .unwrap();
    let (sender, wake) = mpsc::channel();
    let consumer = hub
        .subscribe(Arc::new(move || {
            let _ = sender.send(());
        }))
        .unwrap();
    hub.open(source, PackLimits::default()).unwrap();
    assert!(matches!(
        receive(&consumer, &wake),
        Event::Open {
            source: SOURCE,
            result: Ok(())
        }
    ));
    (hub, consumer, wake)
}

fn receive(consumer: &Consumer, wake: &mpsc::Receiver<()>) -> Event {
    loop {
        let mut event = None;
        consumer.drain(1, u64::MAX, |next| event = Some(next));
        if let Some(event) = event {
            return event;
        }
        wake.recv_timeout(Duration::from_secs(5)).unwrap();
    }
}

pub(super) fn request(
    consumer: &Consumer,
    wake: &mpsc::Receiver<()>,
    key: ResourceKey,
) -> PageLease {
    let target = TargetStamp {
        scene_id: 1,
        slot: 2,
        generation: 3,
        logical_revision: 4,
        device_generation: 5,
        request_epoch: 6,
    };
    let request = consumer.request(key, target, Priority::ROOT).unwrap();
    match receive(consumer, wake) {
        Event::Page {
            key: received_key,
            request: received_request,
            result,
            ..
        } => {
            assert_eq!((received_key, received_request), (key, request));
            result.unwrap()
        }
        other => panic!("expected a leased page, received {other:?}"),
    }
}

pub(super) fn legacy_expected(model: &ModelData, part: u32) -> Vec<u8> {
    let mut bytes = b"W3DGEOM1\x01\x00\x00\x00".to_vec();
    bytes.extend(ASSET.asset.to_le_bytes());
    bytes.extend(ASSET.revision.to_le_bytes());
    for value in [part, 1u32, 1u32] {
        bytes.extend(value.to_le_bytes());
    }
    bytes.extend([0, 3, 0]); // standard, triangle list, no source indices
    bytes.extend(3u32.to_le_bytes());
    bytes.extend(0u32.to_le_bytes());
    bytes.extend(endian_words(&model.primitives[0].mesh.vertex_data));
    bytes.extend(0u32.to_le_bytes());
    bytes.push(0); // default material
    for value in Mat4::IDENTITY.to_cols_array() {
        bytes.extend(value.to_le_bytes());
    }
    bytes.extend(u32::MAX.to_le_bytes()); // absent name
    bytes
}

pub(super) fn endian_words(native: &[u8]) -> Vec<u8> {
    native
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|word| u32::from_ne_bytes(*word).to_le_bytes())
        .collect()
}
