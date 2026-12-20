use std::io;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use engine_render::streaming::geometry::{GeometryIndex, GeometryLimits, INDEX_PAYLOAD};
use engine_render::streaming::manifest::{AssetKey, AssetManifest, MANIFEST_KIND};
use engine_render::streaming::{FileSource, MemorySource, Pack, PackLimits, Source, SourceId};

use crate::Result;
use crate::cli::SourceKind;
use crate::trace::{ObservedSource, ReadLog};

const SOURCE: SourceId = SourceId {
    namespace: 9,
    version: 1,
};

struct Slow(MemorySource);

impl Source for Slow {
    fn id(&self) -> SourceId {
        self.0.id()
    }
    fn len(&self) -> u64 {
        self.0.len()
    }
    fn external_bytes(&self) -> u64 {
        self.0.external_bytes()
    }

    fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> io::Result<()> {
        std::thread::sleep(Duration::from_millis(2));
        self.0.read_exact_at(offset, dst)
    }
}

pub fn source(
    path: &Path,
    kind: SourceKind,
    memory_limit: u64,
) -> Result<(Arc<dyn Source>, ReadLog)> {
    fn observe(source: impl Source) -> (Arc<dyn Source>, ReadLog) {
        let (source, log) = ObservedSource::new(source);
        (Arc::new(source), log)
    }
    let file = FileSource::open(SOURCE, path)?;
    if kind == SourceKind::File {
        return Ok(observe(file));
    }
    let len = file.len();
    if len > memory_limit {
        return Err("memory-backed pack exceeds the configured CPU byte limit".into());
    }
    let len = usize::try_from(len)?;
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(len)?;
    bytes.resize(len, 0);
    file.read_exact_at(0, &mut bytes)?;
    let memory = MemorySource::new(SOURCE, bytes.into());
    Ok(match kind {
        SourceKind::Slow => observe(Slow(memory)),
        _ => observe(memory),
    })
}

pub fn inspect(path: &Path) -> Result<(AssetKey, Option<GeometryIndex>)> {
    let start = Instant::now();
    let (source, log) = source(path, SourceKind::File, 0)?;
    let pack = Pack::open(source, PackLimits::default())?;
    let mut entries = pack
        .entries()
        .iter()
        .filter(|e| e.key.kind == MANIFEST_KIND && e.key.part == 0);
    let entry = entries.next().ok_or("pack has no asset manifest")?;
    if entries.next().is_some() {
        return Err("expected one asset manifest".into());
    }
    let key = AssetKey {
        asset: entry.key.asset,
        revision: entry.key.revision,
    };
    let limits = GeometryLimits::default();
    let manifest = AssetManifest::read(&pack, key, limits.manifest)?;
    let geometry = manifest.geometry.ok_or("pack has no geometry")?;
    let entry = pack
        .entry(geometry.page_key(key))
        .ok_or("pack has no geometry entry")?;
    let index = (entry.payload == INDEX_PAYLOAD)
        .then(|| GeometryIndex::read(&pack, key, geometry, limits))
        .transpose()?;
    let reads = log.snapshot();
    let bytes = reads
        .iter()
        .map(|r| r.range.end - r.range.start)
        .sum::<u64>();
    println!(
        "probe\treads={}\tbytes={bytes}\tns={}",
        reads.len(),
        start.elapsed().as_nanos()
    );
    Ok((key, index))
}
