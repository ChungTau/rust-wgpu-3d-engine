#![cfg(test)]

use std::io;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use engine_core::math::{Mat4, Vec2, Vec3};
use engine_core::{Color, primitives};
use engine_core::{
    ImageData, Indices, MaterialDesc, MeshData, ModelData, ModelPrimitive, PixelFormat,
    StandardVertex,
};

use crate::streaming::codec::{Decode, Sampling, TextureEncoding, TextureFormat};
use crate::streaming::geometry::{
    AuthoredLevel, GeometryCompiler, GeometryIndex, GeometryLimits, GeometryPage, MeshSplits,
};
use crate::streaming::ktx2;
use crate::streaming::manifest::{
    AssetKey, AssetManifest, CookedTexture, Material, MaterialBindings, Sampler, SourcePrecision,
    TextureBinding, TextureRole, TextureVariant, Transfer,
};
use crate::streaming::{MemorySource, Pack, PackLimits, PackWriter, ResourceKey, Source, SourceId};

pub(super) const KEY: AssetKey = AssetKey {
    asset: 0x5239,
    revision: 17,
};
pub(super) const SOURCE: SourceId = SourceId {
    namespace: 0x6341,
    version: 9,
};
pub(super) const SIZE: (u32, u32) = (96, 72);

#[derive(Clone, Copy, Debug)]
pub(super) enum Family {
    Geometry,
    Texture,
}

fn model(fine: bool) -> ModelData {
    raised_model(fine, 0.3)
}

fn raised_model(fine: bool, relief: f32) -> ModelData {
    let positions = [
        [-0.8, -0.7, 0.0],
        [0.8, -0.7, 0.0],
        [-0.8, 0.9, 0.0],
        [-0.25, -0.15, relief],
    ];
    let count = if fine { 4 } else { 3 };
    let vertices = positions[..count]
        .iter()
        .enumerate()
        .map(|(i, &position)| {
            let color = if i == 3 {
                [0.15, 0.85, 0.38, 1.0]
            } else {
                [0.69, 0.43, 0.52, 1.0]
            };
            StandardVertex::new(
                position,
                [0.0, 0.0, 1.0],
                [position[0] * 0.5 + 0.5, position[1] * 0.5 + 0.5],
                color,
            )
        })
        .collect();
    let indices = if fine {
        vec![0, 1, 3, 1, 2, 3, 2, 0, 3]
    } else {
        vec![0, 1, 2]
    };
    let mesh = MeshData::from_standard_vertices(vertices, Some(Indices::U16(indices))).unwrap();
    ModelData {
        primitives: vec![ModelPrimitive {
            mesh: Arc::new(mesh),
            material: Some(0),
            transform: Mat4::IDENTITY,
            name: None,
        }],
        materials: vec![MaterialDesc {
            metallic: 0.0,
            roughness: 0.73,
            ..Default::default()
        }],
        ..Default::default()
    }
}

fn mip(level: u32) -> Vec<u8> {
    let side = 32 >> level;
    let mut bytes = Vec::with_capacity((side * side * 4) as usize);
    for y in 0..side {
        for x in 0..side {
            let color = if level != 0 {
                [117, 141, 97, 255]
            } else if (x / 4 + y / 4) % 2 == 0 {
                [222, 50, 99, 255]
            } else {
                [26, 164, 235, 255]
            };
            bytes.extend_from_slice(&color);
        }
    }
    bytes
}

pub(super) fn reference_image(fine: bool) -> ImageData {
    let level = u32::from(!fine);
    let side = 32 >> level;
    ImageData::new(side, side, PixelFormat::Rgba8UnormSrgb, mip(level)).unwrap()
}

pub(super) struct Fixture {
    pub(super) family: Family,
    pub(super) backing: Arc<[u8]>,
    pub(super) key: ResourceKey,
    pub(super) range: (u64, u64),
    pub(super) leaf_pages: u32,
    pub(super) coarse: ModelData,
    pub(super) fine: ModelData,
}

impl Fixture {
    pub(super) fn new(family: Family) -> Self {
        let coarse = model(false);
        let fine = match family {
            Family::Geometry => model(true),
            Family::Texture => coarse.clone(),
        };
        Self::build(family, coarse, fine, 330)
    }

    pub(super) fn shared_pair() -> Self {
        Self::shared_pair_with_meshlets(false)
    }

    pub(super) fn shared_pair_with_meshlets(repeated: bool) -> Self {
        let mut mesh = primitives::quad(Vec2::splat(0.95));
        if repeated {
            // Repeating the pair 64 times fills 126 triangles in meshlet zero
            // and places the two final triangles in meshlet one.
            mesh.indices = Some(Indices::U16([0, 1, 2, 0, 2, 3].repeat(64)));
        }
        let mesh = Arc::new(mesh);
        let source = ModelData {
            primitives: [-0.62, 0.62]
                .into_iter()
                .enumerate()
                .map(|(i, x)| ModelPrimitive {
                    mesh: mesh.clone(),
                    material: Some(i),
                    transform: Mat4::from_translation(Vec3::X * x),
                    name: Some(format!("shared material placement {i}")),
                })
                .collect(),
            materials: [
                MaterialDesc {
                    base_color: Color::rgb(0.92, 0.22, 0.32),
                    roughness: 0.26,
                    metallic: 0.05,
                    ..Default::default()
                },
                MaterialDesc {
                    base_color: Color::rgb(0.22, 0.72, 0.85),
                    roughness: 0.80,
                    metallic: 0.20,
                    ..Default::default()
                },
            ]
            .into(),
            ..Default::default()
        };
        let ceiling = if repeated { 4096 } else { 330 };
        let fixture = Self::build(Family::Texture, source.clone(), source, ceiling);
        let pack = Pack::open(
            Arc::new(MemorySource::new(SOURCE, fixture.backing.clone())),
            PackLimits::default(),
        )
        .unwrap();
        let limits = GeometryLimits::default();
        let manifest = AssetManifest::read(&pack, KEY, limits.manifest).unwrap();
        let index = GeometryIndex::read(&pack, KEY, manifest.geometry.unwrap(), limits).unwrap();
        assert_eq!(
            (
                index.pages().len(),
                index.meshes().len(),
                index.primitives().len()
            ),
            (if repeated { 1 } else { 2 }, 1, 2)
        );
        if repeated {
            let page = GeometryPage::read(&pack, &index, 1).unwrap();
            let ranges: Vec<_> = page
                .meshlets()
                .iter()
                .map(|meshlet| (meshlet.first_index, meshlet.index_count))
                .collect();
            assert_eq!(ranges, [(0, 378), (378, 6)]);
        } else {
            assert_eq!(
                index
                    .pages()
                    .iter()
                    .map(|part| part.index_count)
                    .collect::<Vec<_>>(),
                [3, 3]
            );
        }
        assert_eq!(manifest.textures.len(), 1);
        assert_eq!(
            manifest.materials[0].bindings.base_color,
            manifest.materials[1].bindings.base_color
        );
        fixture
    }

    pub(super) fn authored_with_texture() -> Self {
        Self::build_with_texture(
            Family::Geometry,
            model(false),
            raised_model(true, 0.05),
            330,
            Some(0),
        )
    }

    fn build(family: Family, coarse: ModelData, fine: ModelData, max_page_bytes: u64) -> Self {
        let tail_base = matches!(family, Family::Texture).then_some(1);
        Self::build_with_texture(family, coarse, fine, max_page_bytes, tail_base)
    }

    fn build_with_texture(
        family: Family,
        coarse: ModelData,
        fine: ModelData,
        max_page_bytes: u64,
        tail_base: Option<u32>,
    ) -> Self {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let limits = GeometryLimits {
            max_page_bytes,
            ..GeometryLimits::default()
        };
        let splits = [MeshSplits {
            mesh: 0,
            children: vec![vec![0, 1, 2]],
        }];
        let levels = [AuthoredLevel {
            model: &coarse,
            splits: &splits,
        }];
        let authored = match family {
            Family::Geometry => &levels[..],
            Family::Texture => &[],
        };
        let geometry = GeometryCompiler::compile(KEY, &fine, authored, limits).unwrap();
        let format = TextureFormat::Rgba8UnormSrgb;
        let variant = KEY.variant(3);
        let levels: Vec<_> = (0..6).map(mip).collect();
        let mip_data: Vec<_> = levels.iter().map(Vec::as_slice).collect();
        let blob = ktx2::write(format, 32, 32, &mip_data, limits.manifest.ktx2).unwrap();
        let pages = ktx2::File::parse(&blob, limits.manifest.ktx2)
            .unwrap()
            .pack_pages(variant)
            .unwrap();
        let textured = tail_base.is_some();
        let mut manifest = AssetManifest {
            key: KEY,
            geometry: Some(geometry.reference()),
            materials: fine
                .materials
                .iter()
                .enumerate()
                .map(|(i, factors)| Material {
                    source_index: Some(i as u32),
                    factors: factors.clone(),
                    bindings: MaterialBindings {
                        base_color: textured.then(|| TextureBinding {
                            texture: 0,
                            tex_coord: 0,
                            sampler: Sampler::default(),
                        }),
                        ..Default::default()
                    },
                })
                .collect(),
            textures: Vec::new(),
        };
        if textured {
            manifest.textures.push(CookedTexture {
                name: None,
                role: TextureRole::BaseColor,
                transfer: Transfer::Srgb,
                source_precision: SourcePrecision::Unorm(8),
                source_dimensions: [32; 2],
                target_dimensions: [32; 2],
                has_alpha: false,
                alpha_cutoff: None,
                exact_height: false,
                signed_hdr: false,
                environment_sh: None,
                fallback: TextureVariant {
                    key: variant,
                    encoding: TextureEncoding::native(format, Decode::Direct, Sampling::Filtering),
                    blob_len: blob.len() as u64,
                    base_dimensions: [32; 2],
                    tail_base: tail_base.unwrap(),
                },
                preferred: vec![],
            });
        }
        let mut writer = PackWriter::new(PackLimits::default());
        let encoded = manifest.encode_page(limits.manifest).unwrap();
        encoded.push_to(&mut writer).unwrap();
        geometry.append_to(&mut writer).unwrap();
        if textured {
            writer.push_blob(&blob, &pages).unwrap();
        }
        let path = std::env::temp_dir().join(format!(
            "w3d-r9-causal-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        writer.finish(&path).unwrap();
        let backing: Arc<[u8]> = std::fs::read(&path).unwrap().into();
        std::fs::remove_file(path).unwrap();

        // Fresh read-only Pack probe excludes body reads from either worker trace.
        let pack = Pack::open(
            Arc::new(MemorySource::new(SOURCE, backing.clone())),
            PackLimits::default(),
        )
        .unwrap();
        let (key, leaf_pages) = match family {
            Family::Geometry => {
                let index = GeometryIndex::read(&pack, KEY, geometry.reference(), limits).unwrap();
                let root = &index.nodes()[index.roots(0).unwrap().start as usize];
                assert_eq!(root.parts.len(), 1);
                let parts = root
                    .children
                    .clone()
                    .flat_map(|node| index.nodes()[node as usize].parts.clone())
                    .collect::<Vec<_>>();
                assert!(parts.len() >= 2);
                assert_eq!(
                    parts
                        .iter()
                        .map(|&id| index.pages()[id as usize - 1].index_count)
                        .sum::<u32>(),
                    9
                );
                let cold = &index.nodes()[(root.children.end - 1) as usize];
                assert_eq!(cold.parts.len(), 1);
                (
                    index.pages()[cold.parts.start as usize - 1].key.key,
                    parts.len() as u32,
                )
            }
            Family::Texture => (variant.mip_key(0), 1),
        };
        let entry = pack.entry(key).unwrap();
        let range = (entry.offset, entry.stored);
        Self {
            family,
            backing,
            key: ResourceKey {
                source: SOURCE,
                key,
            },
            range,
            leaf_pages,
            coarse,
            fine,
        }
    }
}

#[derive(Default)]
struct Trace {
    reads: Vec<(u64, u64)>,
    arrived: bool,
    opened: bool,
}

#[derive(Clone)]
pub(super) struct ReadLog {
    state: Arc<(Mutex<Trace>, Condvar)>,
    range: (u64, u64),
}

impl ReadLog {
    pub(super) fn entered(&self) -> bool {
        self.state.0.lock().unwrap().arrived
    }

    pub(super) fn open_gate(&self) {
        self.state.0.lock().unwrap().opened = true;
        self.state.1.notify_all();
    }

    pub(super) fn reads(&self) -> usize {
        self.state
            .0
            .lock()
            .unwrap()
            .reads
            .iter()
            .filter(|&&(offset, stored)| {
                if offset < self.range.0 + self.range.1 && self.range.0 < offset + stored {
                    assert_eq!((offset, stored), self.range);
                    true
                } else {
                    false
                }
            })
            .count()
    }
}

pub(super) struct Observed {
    backing: MemorySource,
    trace: ReadLog,
    gated: bool,
}

impl Observed {
    pub(super) fn new(fixture: &Fixture) -> (Self, ReadLog) {
        let trace = ReadLog {
            state: Arc::default(),
            range: fixture.range,
        };
        (
            Self {
                backing: MemorySource::new(SOURCE, fixture.backing.clone()),
                trace: trace.clone(),
                gated: matches!(fixture.family, Family::Geometry),
            },
            trace,
        )
    }
}

impl Source for Observed {
    fn id(&self) -> SourceId {
        SOURCE
    }
    fn len(&self) -> u64 {
        self.backing.len()
    }
    fn external_bytes(&self) -> u64 {
        self.backing.external_bytes()
    }

    fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> io::Result<()> {
        let range = (offset, dst.len() as u64);
        if self.gated && range == self.trace.range {
            let (lock, wake) = &*self.trace.state;
            let mut state = lock.lock().unwrap();
            state.arrived = true;
            let (ready, _) = wake
                .wait_timeout_while(state, Duration::from_secs(15), |state| !state.opened)
                .unwrap();
            if !ready.opened {
                return Err(io::ErrorKind::TimedOut.into());
            }
        }
        self.backing.read_exact_at(offset, dst)?;
        self.trace.state.0.lock().unwrap().reads.push(range);
        Ok(())
    }
}
