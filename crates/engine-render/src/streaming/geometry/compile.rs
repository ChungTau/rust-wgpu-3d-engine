use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

use engine_core::{AlphaMode, Indices, MeshData, ModelData, PrimitiveTopology, VertexAttribute};

use super::super::manifest::geometry::{layout_id, read_layout, validate_mesh};
use super::super::manifest::wire::{check_label, count, reserve};
use super::super::manifest::{AssetKey, GeometryPrimitive, GeometryRef};
use super::super::{Pack, PackError, PackWriter, PageSpec, PayloadMeta};
use super::index::{IndexRecords, PartRecord};
use super::{
    Error, GeometryLimits, GeometryMesh, GeometryNode, INDEX_PAYLOAD, PAGE_PAYLOAD, bytes_for, key,
    sum_bytes,
};
use crate::scene::{MeshInfo, MeshUsage};

mod authored;
mod automatic;
mod city;
mod meshlets;

pub use automatic::InferredLevels;
pub use city::{CityGroup, CityInstall, CityOptions, CityPlacement, CityPlan};

use meshlets::MeshPager;

/// A supplied detail level, with its ordered mapping to the next finer level.
pub struct AuthoredLevel<'a> {
    /// Meshes and placements of this level.
    pub model: &'a ModelData,
    /// Triangle correspondence for each shared mesh.
    pub splits: &'a [MeshSplits],
}

/// The next level's ordered triangle ordinals for each parent triangle.
pub struct MeshSplits {
    /// Mesh ID in first placement order.
    pub mesh: u32,
    /// Indexed by this mesh's parent triangle ordinal.
    pub children: Vec<Vec<u32>>,
}

/// Offline compiler for immutable paged geometry.
pub struct GeometryCompiler;

/// Owned paged geometry, ready for borrowing by the pack writer.
#[derive(Debug)]
pub struct CompiledGeometry {
    index: Blob,
    pages: Vec<ContentPage>,
}

#[derive(Debug)]
struct ContentPage {
    blob: Blob,
    record: PartRecord,
}

#[derive(Debug)]
struct Blob {
    bytes: Vec<u8>,
    spec: [PageSpec<'static>; 1],
}

impl Blob {
    fn new(asset: AssetKey, part: u32, payload: PayloadMeta, bytes: Vec<u8>) -> Self {
        let mut spec = PageSpec::whole(key(asset, part), bytes.len() as u64);
        spec.payload = payload;
        Self {
            bytes,
            spec: [spec],
        }
    }

    fn append_to<'a>(&'a self, writer: &mut PackWriter<'a>) -> Result<(), PackError> {
        writer.push_blob(&self.bytes, &self.spec)
    }
}

impl CompiledGeometry {
    /// The independent geometry-index reference to store in the manifest.
    pub fn reference(&self) -> GeometryRef {
        GeometryRef {
            part: 0,
            bytes: self.index.bytes.len() as u64,
        }
    }

    /// Add the index and each independent content part without copying their bytes.
    pub fn append_to<'a>(&'a self, writer: &mut PackWriter<'a>) -> Result<(), PackError> {
        self.index.append_to(writer)?;
        for page in &self.pages {
            page.blob.append_to(writer)?;
        }
        Ok(())
    }
}

impl GeometryCompiler {
    /// Compile a static model without changing placement or triangle order.
    ///
    /// Meshes are shared by their source Arc identity. Meshlets copy full vertex
    /// records and retain source vertex IDs and triangle ordinals.
    pub fn compile(
        asset: AssetKey,
        model: &ModelData,
        levels: &[AuthoredLevel<'_>],
        limits: GeometryLimits,
    ) -> Result<CompiledGeometry, Error> {
        if !levels.is_empty() {
            return authored::compile(asset, model, levels, limits);
        }
        let source = SourceModel::new(model, limits)?;
        compile_chunks(asset, source, limits)
    }
}

impl super::GeometryIndex {
    /// Verify the pack, then compare all decoded occurrences to their original source records.
    ///
    /// Supply the same coarsest-to-finest authored inputs used for compilation.
    /// The supplied mesh records, logical source indices and placements are
    /// checked independently of the wire's node, bounds and fan proofs.
    pub fn verify_against(
        &self,
        pack: &Pack,
        model: &ModelData,
        levels: &[AuthoredLevel<'_>],
        limits: GeometryLimits,
    ) -> Result<(), Error> {
        if levels.len().checked_add(1) != Some(self.levels() as usize) {
            return Err(Error::Invalid("geometry verification level count"));
        }
        self.verify(pack)?;
        for (level, input) in levels
            .iter()
            .map(|level| level.model)
            .chain(std::iter::once(model))
            .enumerate()
        {
            let source = SourceModel::new(input, limits)?;
            if source.meshes.len() != self.meshes().len()
                || source.primitives.len() != self.primitives().len()
                || source
                    .primitives
                    .iter()
                    .zip(self.primitives())
                    .any(|(source, packed)| {
                        source != packed
                            || source.transform.to_cols_array().map(f32::to_bits)
                                != packed.transform.to_cols_array().map(f32::to_bits)
                    })
            {
                return Err(Error::Invalid("geometry source placement mismatch"));
            }
            let mapping = levels
                .get(level)
                .map(|level| authored::ordered_splits(level.splits, source.meshes.len()))
                .transpose()?;
            if let Some(mapping) = &mapping {
                for (mesh, split) in source.meshes.iter().zip(mapping) {
                    let rows = &split
                        .ok_or(Error::Invalid("missing source geometry splits"))?
                        .children;
                    if rows.len() != mesh.triangle_count() {
                        return Err(Error::Invalid("geometry source split parent coverage"));
                    }
                    let mut child = 0;
                    for row in rows {
                        for &ordinal in row {
                            if ordinal != child {
                                return Err(Error::Invalid("geometry source split child order"));
                            }
                            child = child
                                .checked_add(1)
                                .ok_or(Error::Limit("geometry source split count"))?;
                        }
                    }
                }
            }
            for row in self
                .pages()
                .iter()
                .filter(|row| self.node_level(row.node) == Some(level as u32))
            {
                let part = row.key.key.part;
                let expected = self.page_input(part)?;
                let mesh = source.meshes[expected.node.mesh as usize];
                let indices = mesh.indices.as_ref();
                if mesh.layout != expected.mesh.info.layout
                    || mesh.vertex_count != expected.level_mesh.vertices
                    || indices.map_or(0, |indices| indices.len() as u32)
                        != expected.level_mesh.indices
                    || indices.map(Indices::format) != expected.level_mesh.index_format
                {
                    return Err(Error::Invalid("geometry source mesh mismatch"));
                }
                let page = super::GeometryPage::read(pack, self, part)?;
                page.compare_source(mesh)?;
                if let Some(mapping) = &mapping {
                    let split = mapping[expected.node.mesh as usize]
                        .ok_or(Error::Invalid("missing source geometry splits"))?;
                    page.compare_splits(&split.children)?;
                }
            }
        }
        Ok(())
    }
}

struct SourceModel<'a> {
    meshes: Vec<&'a MeshData>,
    primitives: Vec<GeometryPrimitive>,
}

impl<'a> SourceModel<'a> {
    fn new(model: &'a ModelData, limits: GeometryLimits) -> Result<Self, Error> {
        let manifest = limits.manifest;
        if model.primitives.is_empty() {
            return Err(Error::Invalid("empty paged geometry"));
        }
        count(
            model.primitives.len(),
            manifest.max_primitives,
            "geometry primitives",
        )?;
        count(model.materials.len(), manifest.max_materials, "materials")?;
        let mut label_bytes = 0u64;
        for primitive in &model.primitives {
            check_label(primitive.name.as_deref(), manifest.max_label_bytes)?;
            label_bytes = sum_bytes([
                label_bytes,
                primitive.name.as_ref().map_or(0, |name| name.len() as u64),
            ])?;
        }
        let mesh_cap = model.primitives.len().min(manifest.max_meshes as usize);
        // HashMap's rounded buckets and control bytes are temporary. Charge a
        // conservative per-input bound before reserving the table.
        compile_limit(
            limits,
            [
                bytes_for::<GeometryPrimitive>(model.primitives.len())?,
                bytes_for::<&MeshData>(mesh_cap)?,
                bytes_for::<usize>(mesh_cap)?
                    .checked_mul(12)
                    .ok_or(Error::Limit("geometry mesh map"))?,
                label_bytes,
            ],
        )?;
        let mut meshes = reserve(mesh_cap)?;
        let mut ids = HashMap::new();
        ids.try_reserve(mesh_cap).map_err(|_| Error::Allocation)?;
        let mut primitives = reserve(model.primitives.len())?;
        for primitive in &model.primitives {
            let pointer = Arc::as_ptr(&primitive.mesh);
            let mesh = if let Some(&mesh) = ids.get(&pointer) {
                mesh
            } else {
                let mesh = count(meshes.len() + 1, manifest.max_meshes, "geometry meshes")? - 1;
                validate_mesh(&primitive.mesh)?;
                if primitive.mesh.topology != PrimitiveTopology::TriangleList {
                    return Err(Error::Invalid(
                        "paged geometry requires static triangle lists",
                    ));
                }
                count(
                    primitive.mesh.element_count(),
                    u32::MAX,
                    "geometry source elements",
                )?;
                ids.insert(pointer, mesh);
                meshes.push(primitive.mesh.as_ref());
                mesh
            };
            let material = primitive
                .material
                .map(|id| {
                    let material = model
                        .materials
                        .get(id)
                        .ok_or(Error::Invalid("geometry primitive material"))?;
                    if material.alpha_mode == AlphaMode::Blend {
                        return Err(Error::Invalid(
                            "paged geometry does not support blended placement",
                        ));
                    }
                    u32::try_from(id).map_err(|_| Error::Limit("geometry primitive material"))
                })
                .transpose()?;
            primitives.push(GeometryPrimitive {
                mesh,
                material,
                name: copy_label(primitive.name.as_deref())?,
                transform: primitive.transform,
            });
        }
        Ok(Self { meshes, primitives })
    }
}

fn copy_label(name: Option<&str>) -> Result<Option<String>, Error> {
    name.map(|name| {
        let mut copy = String::new();
        copy.try_reserve_exact(name.len())
            .map_err(|_| Error::Allocation)?;
        copy.push_str(name);
        Ok(copy)
    })
    .transpose()
}

fn compile_chunks(
    asset: AssetKey,
    source: SourceModel<'_>,
    limits: GeometryLimits,
) -> Result<CompiledGeometry, Error> {
    let SourceModel { meshes, primitives } = source;
    let total_triangles = sum_bytes(meshes.iter().map(|mesh| mesh.triangle_count() as u64))?;
    let max_parts = max_parts(meshes.len(), &primitives, total_triangles, limits)?;
    let scratch = compile_limit(
        limits,
        [
            bytes_for::<&MeshData>(meshes.capacity())?,
            bytes_for::<GeometryMesh>(meshes.len())?,
            bytes_for::<VertexAttribute>(meshes.len() * 5)?,
            bytes_for::<Range<u32>>(meshes.len())?,
            bytes_for::<GeometryPrimitive>(primitives.capacity())?,
            bytes_for::<GeometryNode>(max_parts)?,
            bytes_for::<ContentPage>(max_parts)?,
            bytes_for::<bool>(meshes.len())?,
            bytes_for::<u32>(max_parts)?,
            sum_bytes(
                primitives
                    .iter()
                    .map(|p| p.name.as_ref().map_or(0, |name| name.capacity() as u64)),
            )?,
        ],
    )?;
    let mut records = IndexRecords {
        meshes: reserve(meshes.len())?,
        primitives,
        roots: reserve(meshes.len())?,
        nodes: reserve(max_parts)?,
    };
    let mut pages = reserve::<ContentPage>(max_parts)?;
    let mut compiled_bytes = 0;
    let mut meshlets_left = limits.max_meshlets;
    for (mesh_id, mesh) in meshes.into_iter().enumerate() {
        let first_node = records.nodes.len() as u32;
        let mut pager = MeshPager::new(
            mesh,
            limits,
            scratch + compiled_bytes,
            0..mesh.triangle_count() as u32,
            false,
        )?;
        while pager.pending() {
            if pages.len() == max_parts {
                return Err(Error::Limit("geometry part count or index bytes"));
            }
            let node_id = records.nodes.len() as u32;
            let part = pages.len() as u32 + 1;
            let plan = pager.plan(meshlets_left)?;
            let shape = plan.shape;
            meshlets_left -= shape.meshlets;
            compiled_bytes = sum_bytes([compiled_bytes, shape.stored()])?;
            compile_limit(limits, [scratch, pager.scratch_bytes(), compiled_bytes])?;
            let blob = Blob::new(
                asset,
                part,
                PAGE_PAYLOAD,
                pager.encode(
                    key(asset, part),
                    mesh_id as u32,
                    node_id,
                    &plan,
                    std::iter::empty(),
                )?,
            );
            pages.push(ContentPage {
                blob,
                record: PartRecord {
                    node: node_id,
                    stored: shape.stored(),
                    vertex_bytes: shape.vertex_bytes(),
                    index_count: shape.indices,
                    meshlets: shape.meshlets,
                    triangle_start: plan.triangle_start,
                },
            });
            records.nodes.push(GeometryNode {
                mesh: mesh_id as u32,
                bounds: plan.bounds,
                error: 0.0,
                children: 0..0,
                parts: part..part + 1,
            });
        }
        records.roots.push(first_node..records.nodes.len() as u32);
        let (bounds, uv_span) = pager.finish()?;
        records.meshes.push(GeometryMesh {
            info: MeshInfo {
                layout: read_layout(layout_id(&mesh.layout)?)?,
                vertex_count: mesh.vertex_count,
                index_count: mesh
                    .indices
                    .as_ref()
                    .map_or(0, |indices| indices.len() as u32),
                index_format: mesh.indices.as_ref().map(Indices::format),
                topology: PrimitiveTopology::TriangleList,
                usage: MeshUsage::Static,
                bounds,
            },
            uv_span: Some(uv_span),
        });
    }
    records.validate(pages.len(), limits, false)?;
    compile_limit(
        limits,
        [scratch, compiled_bytes, records.encoded_bytes(pages.len())?],
    )?;
    let index = records.encode(asset, limits, pages.iter().map(|page| page.record), None)?;
    Ok(CompiledGeometry {
        index: Blob::new(asset, 0, INDEX_PAYLOAD, index),
        pages,
    })
}

fn max_parts(
    meshes: usize,
    primitives: &[GeometryPrimitive],
    triangles: u64,
    limits: GeometryLimits,
) -> Result<usize, Error> {
    use super::index::record_sizes;
    let (header, mesh, primitive, node, part) = record_sizes();
    let placements = sum_bytes(primitives.iter().map(|p| {
        primitive as u64
            + u64::from(p.material.is_some()) * 4
            + p.name.as_ref().map_or(0, |label| label.len() as u64)
    }))?;
    let base = sum_bytes([header as u64, meshes as u64 * mesh as u64, placements])?;
    let by_bytes = limits.index_bytes().saturating_sub(base) / (node + part) as u64;
    let cap = by_bytes
        .min(u64::from(limits.max_pages))
        .min(u64::from(limits.max_nodes))
        .min(u64::from(u32::MAX - 1))
        .min(triangles);
    if cap == 0 || limits.max_depth == 0 {
        return Err(Error::Limit("geometry index, part count or depth"));
    }
    Ok(cap as usize)
}

fn compile_limit(
    limits: GeometryLimits,
    bytes: impl IntoIterator<Item = u64>,
) -> Result<u64, Error> {
    let bytes = sum_bytes(bytes)?;
    if bytes > limits.max_compile_bytes {
        return Err(Error::Limit("geometry compiler memory"));
    }
    Ok(bytes)
}
