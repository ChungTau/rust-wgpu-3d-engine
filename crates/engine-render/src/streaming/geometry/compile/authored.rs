use std::ops::Range;

use engine_core::{Aabb, MeshData, ModelData, PrimitiveTopology, VertexAttribute};

use super::super::index::{
    AUTHORED_NODE_BYTES, AuthoredIndex, AuthoredNode, IndexRecords, LEVEL_MESH_BYTES, LevelMesh,
    PartRecord, Siblings, record_sizes,
};
use super::super::page::merge_span;
use super::super::proof::{Mark, Triangle, check_correspondence, inherited_error, root_chart};
use super::super::{
    Error, GeometryLimits, GeometryMesh, GeometryNode, INDEX_PAYLOAD, PAGE_PAYLOAD, bytes_for, key,
    sum_bytes,
};
use super::meshlets::{MeshPager, native_float, triangle_indices, vertex_record};
use super::{
    AssetKey, AuthoredLevel, Blob, CompiledGeometry, ContentPage, GeometryPrimitive, MeshInfo,
    MeshSplits, MeshUsage, SourceModel, compile_limit, layout_id, max_parts, read_layout, reserve,
};

const ROOT_TRIANGLES: u32 = 256;

struct MeshInput<'a> {
    source: &'a MeshData,
    triangles: Vec<TriangleBuild>,
}

#[derive(Clone, Copy, Default)]
struct TriangleBuild {
    mark: Mark,
    first_child: u32,
    delta: f64,
}

impl MeshInput<'_> {
    fn counts(&self) -> LevelMesh {
        let indices = self.source.indices.as_ref();
        LevelMesh {
            vertices: self.source.vertex_count,
            indices: indices.map_or(0, |indices| indices.len() as u32),
            index_format: indices.map(|indices| indices.format()),
        }
    }

    fn triangle(&self, ordinal: u32) -> Triangle<'_> {
        triangle_indices(self.source, ordinal).map(|vertex| vertex_record(self.source, vertex))
    }

    fn triangle_count(&self) -> u32 {
        self.triangles.len() as u32
    }
}

struct Input<'a> {
    levels: Vec<Vec<MeshInput<'a>>>,
    primitives: Vec<GeometryPrimitive>,
    memory: u64,
}

impl<'a> Input<'a> {
    fn read(
        fine: &'a ModelData,
        levels: &[AuthoredLevel<'a>],
        limits: GeometryLimits,
    ) -> Result<Self, Error> {
        let count = levels
            .len()
            .checked_add(1)
            .ok_or(Error::Limit("authored geometry levels"))?;
        if count > limits.max_depth as usize {
            return Err(Error::Limit("authored geometry levels"));
        }
        let mut memory = compile_limit(limits, [bytes_for::<Vec<MeshInput<'a>>>(count)?])?;
        let mut parsed: Vec<Vec<MeshInput<'a>>> = reserve(count)?;
        let mut placements: Option<Vec<GeometryPrimitive>> = None;
        for model in levels
            .iter()
            .map(|level| level.model)
            .chain(std::iter::once(fine))
        {
            if model.materials != fine.materials {
                return Err(Error::Invalid("authored geometry changed materials"));
            }
            let model_limits = GeometryLimits {
                max_compile_bytes: limits.max_compile_bytes - memory,
                ..limits
            };
            let SourceModel { meshes, primitives } = SourceModel::new(model, model_limits)?;
            if let Some(original) = &placements {
                if original != &primitives
                    || original.iter().zip(&primitives).any(|(a, b)| {
                        a.transform.to_cols_array().map(f32::to_bits)
                            != b.transform.to_cols_array().map(f32::to_bits)
                    })
                {
                    return Err(Error::Invalid(
                        "authored geometry changed placements or mesh sharing",
                    ));
                }
            } else {
                memory =
                    compile_limit(
                        limits,
                        [
                            memory,
                            bytes_for::<GeometryPrimitive>(primitives.capacity())?,
                            sum_bytes(primitives.iter().map(|p| {
                                p.name.as_ref().map_or(0, |name| name.capacity() as u64)
                            }))?,
                        ],
                    )?;
                placements = Some(primitives);
            }
            let refs = bytes_for::<&MeshData>(meshes.capacity())?;
            memory = compile_limit(limits, [memory, bytes_for::<MeshInput<'_>>(meshes.len())?])?;
            compile_limit(limits, [memory, refs])?;
            let mut inputs = reserve(meshes.len())?;
            for mesh in meshes {
                if parsed
                    .first()
                    .is_some_and(|base| base[inputs.len()].source.layout != mesh.layout)
                {
                    return Err(Error::Invalid("authored geometry changed vertex layout"));
                }
                check_used_vertices(mesh, limits, sum_bytes([memory, refs])?)?;
                let triangles = mesh.triangle_count();
                memory = compile_limit(limits, [memory, bytes_for::<TriangleBuild>(triangles)?])?;
                compile_limit(limits, [memory, refs])?;
                let mut proof = reserve(triangles)?;
                proof.resize(triangles, TriangleBuild::default());
                inputs.push(MeshInput {
                    source: mesh,
                    triangles: proof,
                });
            }
            parsed.push(inputs);
        }
        let mut input = Self {
            levels: parsed,
            primitives: placements.ok_or(Error::Invalid("missing authored geometry placements"))?,
            memory,
        };
        input.correspondence(levels, limits)?;
        Ok(input)
    }

    fn correspondence(
        &mut self,
        levels: &[AuthoredLevel<'_>],
        limits: GeometryLimits,
    ) -> Result<(), Error> {
        for mesh in &mut self.levels[0] {
            for id in 0..mesh.triangle_count() {
                mesh.triangles[id as usize].mark.chart =
                    root_chart(mesh.triangle(id), native_float)?;
            }
        }
        compile_limit(
            limits,
            [
                self.memory,
                bytes_for::<Option<&MeshSplits>>(self.levels[0].len())?,
            ],
        )?;
        for (level, authored) in levels.iter().enumerate() {
            let (coarse, fine) = self.levels.split_at_mut(level + 1);
            let coarse = &mut coarse[level];
            let fine = &mut fine[0];
            if coarse.len() != fine.len() {
                return Err(Error::Invalid("authored geometry split mesh count"));
            }
            let by_mesh = ordered_splits(authored.splits, coarse.len())?;
            for ((coarse, fine), split) in coarse.iter_mut().zip(fine).zip(by_mesh) {
                let split = split.ok_or(Error::Invalid("missing authored geometry split mesh"))?;
                apply_splits(coarse, fine, split)?;
            }
        }
        for level in (0..levels.len()).rev() {
            let (parents, children) = self.levels.split_at_mut(level + 1);
            for (parent, children) in parents[level].iter_mut().zip(&children[0]) {
                for proof in &mut parent.triangles {
                    let start = proof.first_child as usize;
                    let end = start + proof.mark.children();
                    let descendant = children.triangles[start..end]
                        .iter()
                        .map(|child| child.mark.error)
                        .fold(0.0, f32::max);
                    proof.mark.error = inherited_error(proof.delta, descendant)?;
                }
            }
        }
        Ok(())
    }
}

pub(super) fn ordered_splits(
    splits: &[MeshSplits],
    meshes: usize,
) -> Result<Vec<Option<&MeshSplits>>, Error> {
    if splits.len() != meshes {
        return Err(Error::Invalid("authored geometry split mesh count"));
    }
    let mut by_mesh = reserve(meshes)?;
    by_mesh.resize(meshes, None);
    for split in splits {
        let entry = by_mesh
            .get_mut(split.mesh as usize)
            .ok_or(Error::Invalid("authored geometry split mesh"))?;
        if entry.replace(split).is_some() {
            return Err(Error::Invalid("duplicate authored geometry split mesh"));
        }
    }
    Ok(by_mesh)
}

fn check_used_vertices(mesh: &MeshData, limits: GeometryLimits, fixed: u64) -> Result<(), Error> {
    let Some(indices) = &mesh.indices else {
        return Ok(());
    };
    let words = (mesh.vertex_count as usize).div_ceil(64);
    compile_limit(limits, [fixed, bytes_for::<u64>(words)?])?;
    let mut used = reserve(words)?;
    used.resize(words, 0u64);
    for vertex in indices.iter() {
        used[vertex as usize / 64] |= 1u64 << (vertex % 64);
    }
    if used
        .iter()
        .map(|word| u64::from(word.count_ones()))
        .sum::<u64>()
        != u64::from(mesh.vertex_count)
    {
        return Err(Error::Invalid(
            "unused source vertices in authored geometry",
        ));
    }
    Ok(())
}

fn apply_splits(
    parent: &mut MeshInput<'_>,
    child: &mut MeshInput<'_>,
    split: &MeshSplits,
) -> Result<(), Error> {
    if split.children.len() != parent.triangles.len() {
        return Err(Error::Invalid("authored geometry split parent coverage"));
    }
    let mut next = 0u32;
    for (ordinal, children) in split.children.iter().enumerate() {
        if !matches!(children.len(), 1 | 3) {
            return Err(Error::Invalid("authored geometry split arity"));
        }
        let end = next
            .checked_add(children.len() as u32)
            .filter(|&end| end <= child.triangle_count())
            .ok_or(Error::Invalid("authored geometry split child range"))?;
        if !children.iter().copied().eq(next..end) {
            return Err(Error::Invalid(
                "authored geometry split child order or coverage",
            ));
        }
        let chart = parent.triangles[ordinal].mark.chart;
        let source = parent.triangle(ordinal as u32);
        let mut mapped = [source; 3];
        for (&id, triangle) in children.iter().zip(&mut mapped) {
            *triangle = child.triangle(id);
        }
        let delta = check_correspondence(source, chart, &mapped[..children.len()], native_float)?;
        parent.triangles[ordinal] = TriangleBuild {
            first_child: next,
            mark: Mark {
                chart,
                fan: children.len() == 3,
                error: 0.0,
            },
            delta,
        };
        for id in next..end {
            child.triangles[id as usize].mark.chart = chart;
        }
        next = end;
    }
    if next != child.triangle_count() {
        return Err(Error::Invalid("unreferenced authored source triangle"));
    }
    Ok(())
}

pub(super) fn compile(
    asset: AssetKey,
    fine: &ModelData,
    levels: &[AuthoredLevel<'_>],
    limits: GeometryLimits,
) -> Result<CompiledGeometry, Error> {
    let Input {
        levels,
        primitives,
        memory,
    } = Input::read(fine, levels, limits)?;
    let meshes = levels[0].len();
    let all_meshes = meshes
        .checked_mul(levels.len())
        .ok_or(Error::Limit("authored geometry mesh metadata"))?;
    let triangles = sum_bytes(
        levels
            .iter()
            .flatten()
            .map(|mesh| u64::from(mesh.triangle_count())),
    )?;
    let (_, _, _, node_bytes, part_bytes) = record_sizes();
    let caps = max_parts(
        meshes,
        &primitives,
        triangles,
        GeometryLimits {
            max_nodes: u32::MAX,
            ..limits
        },
    )?;
    let level_bytes = sum_bytes([4, all_meshes as u64 * LEVEL_MESH_BYTES as u64])?;
    let node_cap = caps.min(limits.max_nodes as usize).min(
        limits.index_bytes().saturating_sub(level_bytes) as usize
            / (node_bytes + AUTHORED_NODE_BYTES + part_bytes),
    );
    let memory = compile_limit(
        limits,
        [
            memory,
            bytes_for::<GeometryMesh>(meshes)?,
            bytes_for::<VertexAttribute>(
                meshes
                    .checked_mul(5)
                    .ok_or(Error::Limit("authored geometry layouts"))?,
            )?,
            bytes_for::<Range<u32>>(meshes)?,
            bytes_for::<LevelMesh>(all_meshes)?,
            bytes_for::<AuthoredNode>(node_cap)?,
            bytes_for::<GeometryNode>(node_cap)?,
            bytes_for::<[f32; 2]>(meshes)?,
            bytes_for::<u32>(all_meshes)?,
            bytes_for::<u32>(node_cap)?,
            bytes_for::<bool>(meshes)?,
        ],
    )?;
    let mut records = IndexRecords {
        meshes: reserve(meshes)?,
        primitives,
        roots: reserve(meshes)?,
        nodes: reserve(node_cap)?,
    };
    let mut authored = AuthoredIndex {
        levels: levels.len() as u32,
        meshes: reserve(all_meshes)?,
        nodes: reserve(node_cap)?,
    };
    authored
        .meshes
        .extend(levels.iter().flatten().map(MeshInput::counts));
    build_hierarchy(&levels, &mut records, &mut authored, node_cap)?;

    let fixed_index = sum_bytes([
        records.encoded_bytes(0)?,
        authored.stored()?,
        meshes as u64 * record_sizes().1 as u64,
    ])?;
    let keep_parts =
        caps.min(limits.index_bytes().saturating_sub(fixed_index) as usize / part_bytes);
    let memory = compile_limit(limits, [memory, bytes_for::<ContentPage>(keep_parts)?])?;
    let mut pages = reserve(keep_parts)?;
    let mut uv_spans = reserve(meshes)?;
    uv_spans.resize(meshes, [f32::INFINITY; 2]);
    let mut meshlets_left = limits.max_meshlets;
    let mut stored = 0u64;
    for (id, (node, auth)) in records
        .nodes
        .iter_mut()
        .zip(&mut authored.nodes)
        .enumerate()
    {
        let mesh = &levels[auth.level as usize][node.mesh as usize];
        let m = sum_bytes([memory, stored])?;
        let mut pager = MeshPager::new(mesh.source, limits, m, auth.triangles.clone(), true)?;
        let first = pages.len() as u32 + 1;
        while pager.pending() {
            if pages.len() == keep_parts {
                return Err(Error::Limit("authored geometry parts or index bytes"));
            }
            let part = pages.len() as u32 + 1;
            let plan = pager.plan(meshlets_left)?;
            let shape = plan.shape;
            meshlets_left -= shape.meshlets;
            stored = sum_bytes([stored, shape.stored()])?;
            compile_limit(limits, [memory, stored, pager.scratch_bytes()])?;
            let start = plan.triangle_start as usize;
            let end = start + (shape.indices / 3) as usize;
            let marks = mesh.triangles[start..end].iter().map(|proof| proof.mark);
            let bytes = pager.encode(key(asset, part), node.mesh, id as u32, &plan, marks)?;
            pages.push(ContentPage {
                blob: Blob::new(asset, part, PAGE_PAYLOAD, bytes),
                record: PartRecord {
                    node: id as u32,
                    stored: shape.stored(),
                    vertex_bytes: shape.vertex_bytes(),
                    index_count: shape.indices,
                    meshlets: shape.meshlets,
                    triangle_start: plan.triangle_start,
                },
            });
        }
        let (bounds, span) = pager.finish()?;
        auth.local_bounds = bounds;
        node.bounds = bounds;
        node.parts = first..pages.len() as u32 + 1;
        node.error = mesh.triangles[auth.triangles.start as usize..auth.triangles.end as usize]
            .iter()
            .map(|triangle| triangle.mark.error)
            .fold(0.0, f32::max);
        merge_span(&mut uv_spans[node.mesh as usize], span);
    }
    for id in (0..records.nodes.len()).rev() {
        let mut bounds = records.nodes[id].bounds;
        for child in records.nodes[id].children.clone() {
            bounds = bounds.union(&records.nodes[child as usize].bounds);
        }
        records.nodes[id].bounds = bounds;
    }
    for (id, mesh) in levels
        .last()
        .ok_or(Error::Invalid("missing finest authored source"))?
        .iter()
        .enumerate()
    {
        let counts = mesh.counts();
        let roots = &records.roots[id];
        let bounds = records.nodes[roots.start as usize..roots.end as usize]
            .iter()
            .fold(Aabb::EMPTY, |bounds, root| bounds.union(&root.bounds));
        records.meshes.push(GeometryMesh {
            info: MeshInfo {
                layout: read_layout(layout_id(&mesh.source.layout)?)?,
                vertex_count: counts.vertices,
                index_count: counts.indices,
                index_format: counts.index_format,
                topology: PrimitiveTopology::TriangleList,
                usage: MeshUsage::Static,
                bounds,
            },
            uv_span: Some(uv_spans[id]),
        });
    }
    records.validate(pages.len(), limits, true)?;
    authored.validate(&records)?;
    for (id, node) in records.nodes.iter().enumerate() {
        if node.children.is_empty() {
            continue;
        }
        let group = Siblings::new(&records.nodes, id as u32)?;
        let scratch = group.scratch_bytes()?;
        let mut bytes = sum_bytes([scratch, scratch])?;
        let stride = records.meshes[node.mesh as usize].info.layout.stride;
        for part in group.parts() {
            let shape = pages[part as usize - 1].record.shape(stride, true)?;
            bytes = sum_bytes([bytes, shape.witness_bytes()?])?;
        }
        if bytes > limits.max_sibling_bytes {
            return Err(Error::Limit("geometry sibling proof bytes"));
        }
    }
    compile_limit(
        limits,
        [
            memory,
            stored,
            records.encoded_bytes(pages.len())?,
            authored.stored()?,
        ],
    )?;
    let index = records.encode(
        asset,
        limits,
        pages.iter().map(|page| page.record),
        Some(&authored),
    )?;
    Ok(CompiledGeometry {
        index: Blob::new(asset, 0, INDEX_PAYLOAD, index),
        pages,
    })
}

fn build_hierarchy(
    levels: &[Vec<MeshInput<'_>>],
    records: &mut IndexRecords,
    authored: &mut AuthoredIndex,
    cap: usize,
) -> Result<(), Error> {
    for (mesh, source) in levels[0].iter().enumerate() {
        let first = records.nodes.len() as u32;
        let mut start = 0;
        while start < source.triangle_count() {
            let end = start
                .saturating_add(ROOT_TRIANGLES)
                .min(source.triangle_count());
            add_node(records, authored, mesh as u32, 0, start..end, cap)?;
            start = end;
        }
        records.roots.push(first..records.nodes.len() as u32);
    }
    let mut parent = 0usize;
    while parent < records.nodes.len() {
        let source = &authored.nodes[parent];
        let mesh = records.nodes[parent].mesh;
        let level = source.level;
        if (level as usize + 1) < levels.len() {
            let parents = &levels[level as usize][mesh as usize].triangles;
            let first = parents[source.triangles.start as usize].first_child;
            let last = &parents[source.triangles.end as usize - 1];
            let end = last.first_child + last.mark.children() as u32;
            let first_node = records.nodes.len() as u32;
            let middle = first + (end - first).div_ceil(2);
            add_node(records, authored, mesh, level + 1, first..middle, cap)?;
            if middle < end {
                add_node(records, authored, mesh, level + 1, middle..end, cap)?;
            }
            records.nodes[parent].children = first_node..records.nodes.len() as u32;
        }
        parent += 1;
    }
    Ok(())
}

fn add_node(
    records: &mut IndexRecords,
    authored: &mut AuthoredIndex,
    mesh: u32,
    level: u32,
    triangles: Range<u32>,
    cap: usize,
) -> Result<(), Error> {
    if records.nodes.len() == cap || triangles.is_empty() {
        return Err(Error::Limit("authored geometry nodes"));
    }
    records.nodes.push(GeometryNode {
        mesh,
        bounds: Aabb::EMPTY,
        error: 0.0,
        children: 0..0,
        parts: 0..0,
    });
    authored.nodes.push(AuthoredNode {
        level,
        triangles,
        local_bounds: Aabb::EMPTY,
    });
    Ok(())
}
