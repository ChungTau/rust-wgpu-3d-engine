//! Infer authored R8 levels only from consecutive orientable full-record fans.

use std::sync::Arc;

use engine_core::{Indices, MeshData, ModelData, ModelPrimitive};

use super::super::proof::{check_correspondence, root_chart};
use super::meshlets::{native_float, triangle_indices, vertex_record};
use super::{
    AssetKey, AuthoredLevel, CompiledGeometry, Error, GeometryCompiler, GeometryLimits, MeshSplits,
    SourceModel, sum_bytes,
};

/// Owned inferred source models and triangle maps, ordered coarsest first.
pub type InferredLevels = Vec<(ModelData, Vec<MeshSplits>)>;

impl GeometryCompiler {
    /// Recognize exact full-record fan connectivity without reordering source triangles.
    ///
    /// The authored compiler validates the inferred hierarchy and computes the
    /// existing geometric error bounds. Unprovable levels are omitted. The
    /// supplied finest model is always preserved as the source of truth.
    pub fn compile_automatic(
        asset: AssetKey,
        model: &ModelData,
        limits: GeometryLimits,
    ) -> Result<(CompiledGeometry, InferredLevels), Error> {
        let mut levels: InferredLevels = Vec::new();
        let mut receipts = Vec::new();
        let mut retained = 0u64;
        // Allow for compiling the normal authored proof beside the owned levels.
        let inference_budget = limits.max_compile_bytes / 2;
        for _ in 1..limits.max_depth.min(12) {
            let finer = levels.last().map_or(model, |(model, _)| model);
            let source = SourceModel::new(
                finer,
                GeometryLimits {
                    max_compile_bytes: inference_budget.saturating_sub(retained),
                    ..limits
                },
            );
            let Ok(source) = source else { break };
            let charge = memory(finer, &source)?;
            if retained.saturating_add(charge) > inference_budget {
                break;
            }
            let Some(level) = coarsen(finer, source)? else {
                break;
            };
            retained += charge;
            receipts.push(charge);
            levels.push(level);
        }
        levels.reverse();
        receipts.reverse();

        let mut first = 0;
        while first < levels.len() {
            let compiled = {
                let levels: Vec<_> = levels[first..]
                    .iter()
                    .map(|(model, splits)| AuthoredLevel { model, splits })
                    .collect();
                GeometryCompiler::compile(
                    asset,
                    model,
                    &levels,
                    GeometryLimits {
                        max_compile_bytes: limits.max_compile_bytes - retained,
                        ..limits
                    },
                )
            };
            match compiled {
                Ok(compiled) => {
                    levels.drain(..first);
                    return Ok((compiled, levels));
                }
                Err(Error::Invalid(_) | Error::Limit(_)) => {
                    // Reclaim the dropped hierarchy before retrying with the
                    // next finer model. Its checked authored charts can differ.
                    let gap = std::mem::take(&mut levels[first]);
                    drop(gap);
                    retained -= receipts[first];
                    first += 1;
                }
                Err(error) => return Err(error),
            }
        }
        GeometryCompiler::compile(asset, model, &[], limits).map(|compiled| (compiled, Vec::new()))
    }
}

fn memory(model: &ModelData, source: &SourceModel<'_>) -> Result<u64, Error> {
    sum_bytes(
        [
            model.primitives.len() as u64 * 256,
            model.materials.len() as u64 * 256,
            source.meshes.len() as u64 * 256,
        ]
        .into_iter()
        .chain(
            model
                .primitives
                .iter()
                .map(|p| p.name.as_ref().map_or(0, |n| n.len() as u64)),
        )
        .chain(
            model
                .materials
                .iter()
                .map(|m| m.name.as_ref().map_or(0, |n| n.len() as u64)),
        )
        .chain(source.meshes.iter().flat_map(|m| {
            [
                m.vertex_data.len() as u64,
                u64::from(m.vertex_count) * 4,
                m.triangle_count() as u64 * 100,
            ]
        })),
    )
}

fn coarsen(
    model: &ModelData,
    source: SourceModel<'_>,
) -> Result<Option<(ModelData, Vec<MeshSplits>)>, Error> {
    let mut meshes = Vec::with_capacity(source.meshes.len());
    let mut splits = Vec::with_capacity(source.meshes.len());
    let mut any = false;
    for (id, mesh) in source.meshes.into_iter().enumerate() {
        let len = mesh.triangle_count() as u32;
        let mut ordinal = 0u32;
        let mut children = Vec::new();
        let mut indices = Vec::new();
        while ordinal < len {
            let fan = (len - ordinal >= 3)
                .then(|| parent(mesh, ordinal))
                .flatten();
            let span = if let Some(corners) = fan {
                indices.extend(corners);
                any = true;
                3
            } else {
                indices.extend(triangle_indices(mesh, ordinal));
                1
            };
            children.push((ordinal..ordinal + span).collect());
            ordinal += span;
        }
        meshes.push(compact(mesh, indices)?);
        splits.push(MeshSplits {
            mesh: id as u32,
            children,
        });
    }
    if !any {
        return Ok(None);
    }
    let primitives = source
        .primitives
        .into_iter()
        .map(|row| ModelPrimitive {
            mesh: Arc::clone(&meshes[row.mesh as usize]),
            material: row.material.map(|id| id as usize),
            transform: row.transform,
            name: row.name,
        })
        .collect();
    Ok(Some((
        ModelData {
            primitives,
            materials: model.materials.clone(),
            images: Vec::new(),
        },
        splits,
    )))
}

fn parent(mesh: &MeshData, first: u32) -> Option<[u32; 3]> {
    let child_ids = [first, first + 1, first + 2].map(|id| triangle_indices(mesh, id));
    let record = |i| vertex_record(mesh, i);
    let children = child_ids.map(|tri| tri.map(record));
    for i in 0..3 {
        let [a, b, p] = [
            child_ids[0][i],
            child_ids[0][(i + 1) % 3],
            child_ids[0][(i + 2) % 3],
        ];
        for j in 0..3 {
            let [other_b, c, other_p] = [
                child_ids[1][j],
                child_ids[1][(j + 1) % 3],
                child_ids[1][(j + 2) % 3],
            ];
            if record(b) != record(other_b) || record(p) != record(other_p) {
                continue;
            }
            let corners = [a, b, c];
            let parent = corners.map(record);
            if let Ok(chart) = root_chart(parent, native_float)
                && check_correspondence(parent, chart, &children, native_float).is_ok()
            {
                return Some(corners);
            }
        }
    }
    None
}

fn compact(mesh: &MeshData, mut indices: Vec<u32>) -> Result<Arc<MeshData>, Error> {
    let stride = mesh.layout.stride as usize;
    let mut map = vec![u32::MAX; mesh.vertex_count as usize];
    let mut vertices = Vec::new();
    for index in &mut indices {
        let old = *index as usize;
        if map[old] == u32::MAX {
            map[old] = (vertices.len() / stride) as u32;
            vertices.extend_from_slice(vertex_record(mesh, *index));
        }
        *index = map[old];
    }
    Ok(Arc::new(MeshData::new(
        mesh.layout.clone(),
        vertices,
        Some(Indices::compact(indices, mesh.topology)),
        mesh.topology,
    )?))
}
