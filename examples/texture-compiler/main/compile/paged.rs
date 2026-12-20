use engine_core::{
    AssetError, ModelData,
    gltf_loader::{GltfDiscovery, GltfDiscoveryLimits, GltfLimits, GltfLoader},
};
use engine_render::streaming::geometry::{AuthoredLevel, MeshSplits};

use super::{Cooker, LocalSource, MIB, Report, checked_sum, source_error, source_event};
use crate::{
    cli::LevelPaths,
    contract::{Fault, Outcome},
    fail, reserve,
};

const PRIMARY_BYTES: u64 = 32 * MIB;
const RESOURCE_BYTES: u64 = 64 * MIB;
const DOCUMENT_BYTES: u64 = 32 * MIB;
const MESH_BYTES: u64 = 24 * MIB;
const SPLIT_BYTES: u64 = 8 * MIB;
const SPLIT_ROWS: usize = 262_144;
const LEVEL_RETENTION: u64 = 56 * MIB;
const LEVEL_DISCOVERY: u64 = PRIMARY_BYTES + 2 * RESOURCE_BYTES + DOCUMENT_BYTES + LEVEL_RETENTION;

pub(crate) struct PagedSource {
    pub model: ModelData,
    pub authored: Vec<(ModelData, Vec<MeshSplits>)>,
}

impl PagedSource {
    pub fn levels(&self) -> Outcome<Vec<AuthoredLevel<'_>>> {
        let mut levels = reserve(self.authored.len())?;
        levels.extend(
            self.authored
                .iter()
                .map(|(model, splits)| AuthoredLevel { model, splits }),
        );
        Ok(levels)
    }
}

impl Cooker {
    pub(super) fn load_authored_levels(
        &mut self,
        paths: &[LevelPaths],
        finest: &GltfDiscovery<'_>,
        local: &mut LocalSource,
        report: &mut Report,
    ) -> Outcome<Vec<(ModelData, Vec<MeshSplits>)>> {
        let mut levels = reserve(paths.len())?;
        for (order, paths) in paths.iter().enumerate() {
            if self.work(0)? < LEVEL_DISCOVERY {
                return Err(fail(Fault::Limit, "authored geometry discovery memory"));
            }
            let model_path = paths
                .model
                .to_str()
                .ok_or_else(|| fail(Fault::Source, "invalid authored model path"))?;
            let splits_path = paths
                .splits
                .to_str()
                .ok_or_else(|| fail(Fault::Source, "invalid authored split path"))?;
            let primary = local.read_external(model_path, PRIMARY_BYTES)?;
            let mapping = local.read_external(splits_path, SPLIT_BYTES)?;
            report
                .digest
                .field(b"geometry-level-order", &(order as u64).to_le_bytes());
            source_event(report, "authored_model", model_path, &primary)?;
            source_event(report, "authored_splits", splits_path, &mapping)?;
            let splits = parse_splits(&mapping)?;
            drop(mapping);

            let mut admission = GltfDiscoveryLimits::default();
            admission.resources.max_input_bytes = PRIMARY_BYTES;
            admission.resources.max_document_bytes = Some(DOCUMENT_BYTES);
            admission.resources.max_buffer_bytes = RESOURCE_BYTES;
            admission.max_encoded_image_bytes = RESOURCE_BYTES;
            let mut resolver_failure = None;
            let directory = model_path.rsplit_once('/').map(|(parent, _)| parent);
            let result = GltfLoader::new().discover(&primary, &admission, |request| {
                let name = directory.map_or_else(
                    || request.path.to_owned(),
                    |parent| format!("{parent}/{}", request.path),
                );
                local
                    .read_external(&name, request.max_bytes)
                    .and_then(|bytes| {
                        source_event(report, "authored_resource", &name, &bytes)?;
                        Ok(bytes)
                    })
                    .map_err(|error| {
                        resolver_failure = Some(error);
                        AssetError::Parse("authored source admission failed".into())
                    })
            });
            if let Some(error) = resolver_failure {
                return Err(error);
            }

            let source = result.map_err(source_error)?;
            validate_static_geometry(&source)?;
            if source.materials != finest.materials
                || source.images.len() != finest.images.len()
                || (0..source.images.len())
                    .any(|index| source.image_bytes(index) != finest.image_bytes(index))
            {
                return Err(fail(
                    Fault::Source,
                    "authored level changes material or texture content",
                ));
            }
            let limits = GltfLimits::DEFAULT
                .with_max_mesh_bytes(MESH_BYTES)
                .with_max_primitives(self.limits.max_primitives.min(65_536) as usize);
            let model = source.load_geometry(&limits).map_err(source_error)?;
            levels.push((model, splits));
            self.other_memory = checked_sum(
                "authored model retention",
                &[self.other_memory, LEVEL_RETENTION],
            )?;
        }
        Ok(levels)
    }
}

pub(super) fn validate_static_geometry(source: &GltfDiscovery<'_>) -> Outcome<()> {
    source.validate_static_geometry().map_err(|err| {
        fail(
            Fault::Source,
            format!("{err}. Omit --geometry paged to compile legacy geometry"),
        )
    })
}

fn parse_splits(bytes: &[u8]) -> Outcome<Vec<MeshSplits>> {
    let text = std::str::from_utf8(bytes)
        .ok()
        .filter(|text| text.is_ascii())
        .ok_or_else(|| fail(Fault::Source, "splits must contain ASCII decimals"))?;
    let mut meshes: Vec<MeshSplits> = Vec::new();
    let mut rows = 0;
    let mut next_child = 0;
    for (line, text) in text.lines().enumerate() {
        let invalid = || {
            fail(
                Fault::Source,
                format!("invalid ordered triangle split on line {}", line + 1),
            )
        };
        let mut fields = text.split_ascii_whitespace();
        let Some(mesh) = fields.next() else { continue };
        rows += 1;
        if rows > SPLIT_ROWS {
            return Err(fail(Fault::Limit, "authored split row count"));
        }
        let decimal = |field: &str| {
            if !field.bytes().all(|byte| byte.is_ascii_digit()) {
                return Err(invalid());
            }
            field.parse::<u32>().map_err(|_| invalid())
        };
        let mesh = decimal(mesh)?;
        let parent = decimal(fields.next().ok_or_else(invalid)?)?;
        if mesh as usize == meshes.len() && parent == 0 {
            next_child = 0;
            meshes
                .try_reserve(1)
                .map_err(|err| fail(Fault::Limit, err))?;
            meshes.push(MeshSplits {
                mesh,
                children: Vec::new(),
            });
        }
        let entry = meshes
            .last_mut()
            .filter(|entry| entry.mesh == mesh && entry.children.len() == parent as usize)
            .ok_or_else(invalid)?;
        let mut children = [0; 3];
        let mut count = 0;
        for field in fields {
            *children.get_mut(count).ok_or_else(invalid)? = decimal(field)?;
            count += 1;
        }
        let end = next_child + count as u32;
        if !matches!(count, 1 | 3) || !children[..count].iter().copied().eq(next_child..end) {
            return Err(invalid());
        }
        next_child = end;
        let mut ordinals = reserve(count)?;
        ordinals.extend_from_slice(&children[..count]);
        entry
            .children
            .try_reserve(1)
            .map_err(|err| fail(Fault::Limit, err))?;
        entry.children.push(ordinals);
    }
    if meshes.is_empty() {
        return Err(fail(Fault::Source, "split file is empty"));
    }
    Ok(meshes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_are_ascii_bounded_and_ordered() {
        let parsed = parse_splits(b"0 0 0 1 2\r\n0 1 3\n\n1 0 0").unwrap();
        assert_eq!(parsed[0].children, [vec![0, 1, 2], vec![3]]);
        assert_eq!(parsed[1].children, [vec![0]]);
        for input in [
            "",
            "0 0 0 1",
            "0 0 0 0 0",
            "0 0 1 0 2",
            "0 0 0 1 2 3",
            "0 0 0\n0 0 1",
            "0 1 0",
            "1 0 0",
            "0 0 +1",
            "0 0 4294967296",
            "0 0 α",
        ] {
            assert_eq!(
                parse_splits(input.as_bytes()).err().unwrap().kind,
                Fault::Source
            );
        }
    }
}
