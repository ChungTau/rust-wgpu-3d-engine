use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use engine_core::math::Mat4;
use engine_core::{MeshData, ModelData, ModelPrimitive};
use engine_render::streaming::geometry::{AuthoredLevel, GeometryCompiler, GeometryLimits};
use engine_render::streaming::manifest::{AssetKey, AssetManifest, Material, MaterialBindings};
use engine_render::streaming::{FileSource, Pack, PackLimits, PackWriter, PageSpec, SourceId};

pub(super) const ASSET: AssetKey = AssetKey {
    asset: 85,
    revision: 11,
};
pub(super) const SOURCE: SourceId = SourceId {
    namespace: 197,
    version: 42,
};

pub(super) fn model(mesh: Arc<MeshData>) -> ModelData {
    ModelData {
        primitives: vec![ModelPrimitive {
            mesh,
            material: None,
            transform: Mat4::IDENTITY,
            name: Some("geometry witness".into()),
        }],
        ..ModelData::default()
    }
}

pub(super) struct Cooked {
    pub(super) pack: PathBuf,
    directory: PathBuf,
}

impl Cooked {
    pub(super) fn write(
        model: &ModelData,
        authored: &[AuthoredLevel<'_>],
        limits: GeometryLimits,
    ) -> Self {
        Self::write_with(model, authored, limits, |_| None)
    }

    pub(super) fn write_with(
        model: &ModelData,
        authored: &[AuthoredLevel<'_>],
        limits: GeometryLimits,
        configure: impl FnOnce(&mut AssetManifest) -> Option<(Vec<u8>, Vec<PageSpec<'static>>)>,
    ) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let directory = loop {
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir()
                .join(format!("w3d-geometry-oracle-{}-{id}", std::process::id()));
            match fs::create_dir(&path) {
                Ok(()) => break path,
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(error) => panic!("could not create fixture directory: {error}"),
            }
        };
        let fixture = Self {
            pack: directory.join("asset.pack"),
            directory,
        };
        let compiled = GeometryCompiler::compile(ASSET, model, authored, limits).unwrap();
        let mut manifest = AssetManifest {
            key: ASSET,
            geometry: Some(compiled.reference()),
            materials: model
                .materials
                .iter()
                .enumerate()
                .map(|(i, factors)| Material {
                    source_index: Some(i as u32),
                    factors: factors.clone(),
                    bindings: MaterialBindings::default(),
                })
                .collect(),
            textures: Vec::new(),
        };
        let texture = configure(&mut manifest);
        let manifest = manifest.encode_page(limits.manifest).unwrap();
        let mut writer = PackWriter::new(PackLimits::default());
        manifest.push_to(&mut writer).unwrap();
        if let Some((blob, pages)) = &texture {
            writer.push_blob(blob, pages).unwrap();
        }
        compiled.append_to(&mut writer).unwrap();
        writer.finish(&fixture.pack).unwrap();
        fixture
    }

    pub(super) fn open_file(&self) -> Pack {
        let source = Arc::new(FileSource::open(SOURCE, &self.pack).unwrap());
        Pack::open(source, PackLimits::default()).unwrap()
    }
}

impl Drop for Cooked {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.pack);
        let _ = fs::remove_dir(&self.directory);
    }
}
