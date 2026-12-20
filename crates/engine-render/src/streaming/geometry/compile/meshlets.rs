use std::ops::Range;

use engine_core::{Aabb, Indices, MeshData};

use super::super::super::manifest::wire::reserve;
use super::super::page::{
    MIN_BYTES, PageEncoder, Shape, merge_span, position, tex_coord, triangle_span,
};
use super::super::proof::Mark;
use super::super::{
    Error, GeometryLimits, Key, MAX_INDICES, MAX_VERTICES, Meshlet, bytes_for, valid_bounds,
};
use super::compile_limit;

pub(super) struct MeshPager<'a> {
    mesh: &'a MeshData,
    max_page_bytes: u64,
    triangle: u32,
    triangles: u32,
    clusters: Vec<Meshlet>,
    source_coverage: Vec<u64>,
    bounds: Aabb,
    uv_span: [f32; 2],
    scratch: u64,
    authored: bool,
}

pub(super) struct PagePlan {
    pub(super) shape: Shape,
    pub(super) bounds: Aabb,
    pub(super) triangle_start: u32,
    span: [f32; 2],
}

impl<'a> MeshPager<'a> {
    pub(super) fn new(
        mesh: &'a MeshData,
        limits: GeometryLimits,
        retained: u64,
        triangles: Range<u32>,
        authored: bool,
    ) -> Result<Self, Error> {
        let max_page_bytes = limits.page_bytes();
        if max_page_bytes < MIN_BYTES || limits.max_meshlets == 0 {
            return Err(Error::Limit("geometry part bytes or meshlets"));
        }
        let triangle_count = triangles.end - triangles.start;
        let least_meshlet = Shape {
            stride: mesh.layout.stride,
            vertices: 1,
            indices: 3,
            meshlets: 1,
            authored,
        };
        let empty_page = Shape {
            vertices: 0,
            indices: 0,
            meshlets: 0,
            ..least_meshlet
        };
        let min_cluster_bytes = least_meshlet.stored() - empty_page.stored();
        let clusters = ((max_page_bytes - empty_page.stored()) / min_cluster_bytes)
            .min(u64::from(triangle_count))
            .min(u64::from(limits.max_meshlets))
            .min(u64::from(u32::MAX / MAX_INDICES)) as usize;
        let coverage_words = if !authored && mesh.indices.is_some() {
            (mesh.vertex_count as usize).div_ceil(64)
        } else {
            0
        };
        let scratch = compile_limit(
            limits,
            [
                bytes_for::<Meshlet>(clusters)?,
                bytes_for::<u64>(coverage_words)?,
                size_of::<Cluster>() as u64,
            ],
        )?;
        compile_limit(limits, [retained, scratch])?;
        let mut source_coverage = reserve(coverage_words)?;
        source_coverage.resize(coverage_words, 0);
        Ok(Self {
            mesh,
            max_page_bytes,
            triangle: triangles.start,
            triangles: triangles.end,
            clusters: reserve(clusters)?,
            source_coverage,
            bounds: Aabb::EMPTY,
            uv_span: [f32::INFINITY; 2],
            scratch,
            authored,
        })
    }

    pub(super) fn pending(&self) -> bool {
        self.triangle < self.triangles
    }

    pub(super) fn scratch_bytes(&self) -> u64 {
        self.scratch
    }

    pub(super) fn plan(&mut self, meshlets_left: u32) -> Result<PagePlan, Error> {
        self.clusters.clear();
        let triangle_start = self.triangle;
        let mut shape = Shape {
            stride: self.mesh.layout.stride,
            vertices: 0,
            indices: 0,
            meshlets: 0,
            authored: self.authored,
        };
        let mut bounds = Aabb::EMPTY;
        let mut span = [f32::INFINITY; 2];
        for _ in 0..self.clusters.capacity().min(meshlets_left as usize) {
            if !self.pending() {
                break;
            }
            let mut cluster = Cluster::default();
            let mut cluster_bounds = Aabb::EMPTY;
            let mut cluster_span = [f32::INFINITY; 2];
            let first = self.triangle;
            while self.pending() {
                let source = triangle_indices(self.mesh, self.triangle);
                let added = cluster.count_new(source);
                let indices = (self.triangle - first + 1) * 3;
                let vertices = cluster.count + added;
                if vertices > MAX_VERTICES || indices > MAX_INDICES {
                    break;
                }
                let candidate = Shape {
                    vertices: shape.vertices + vertices,
                    indices: shape.indices + indices,
                    meshlets: shape.meshlets + 1,
                    ..shape
                };
                if candidate.stored() > self.max_page_bytes {
                    break;
                }
                cluster.append(source);
                for id in source {
                    if let Some(word) = self.source_coverage.get_mut(id as usize / 64) {
                        *word |= 1u64 << (id % 64);
                    }
                    cluster_bounds
                        .expand_to_include(position(vertex_record(self.mesh, id), native_float));
                }
                let uv = source.map(|id| tex_coord(vertex_record(self.mesh, id), native_float));
                merge_span(&mut cluster_span, triangle_span(uv)?);
                self.triangle += 1;
            }
            let index_count = (self.triangle - first) * 3;
            if index_count == 0 {
                break;
            }
            if !valid_bounds(cluster_bounds) {
                return Err(Error::Invalid("geometry meshlet bounds"));
            }
            self.clusters.push(Meshlet {
                bounds: cluster_bounds,
                uv_span: Some(cluster_span),
                first_vertex: shape.vertices,
                vertex_count: cluster.count,
                first_index: shape.indices,
                index_count,
            });
            shape.vertices += cluster.count;
            shape.indices += index_count;
            shape.meshlets += 1;
            bounds = bounds.union(&cluster_bounds);
            merge_span(&mut span, cluster_span);
        }
        if shape.meshlets == 0 {
            return Err(Error::Limit("geometry part bytes or meshlets"));
        }
        self.bounds = self.bounds.union(&bounds);
        merge_span(&mut self.uv_span, span);
        Ok(PagePlan {
            shape,
            bounds,
            triangle_start,
            span,
        })
    }

    pub(super) fn encode(
        &self,
        key: Key,
        mesh: u32,
        node: u32,
        plan: &PagePlan,
        marks: impl ExactSizeIterator<Item = Mark>,
    ) -> Result<Vec<u8>, Error> {
        let mut encoder = PageEncoder::new(
            key,
            mesh,
            node,
            plan.shape,
            plan.bounds,
            plan.span,
            &self.clusters,
        )?;
        debug_assert_eq!(
            marks.len(),
            if self.authored {
                (plan.shape.indices / 3) as usize
            } else {
                0
            }
        );
        for (ordinal, mark) in marks.enumerate() {
            encoder.mark(ordinal as u32, mark);
        }
        for meshlet in &self.clusters {
            let mut cluster = Cluster::default();
            let first = meshlet.first_index / 3;
            for triangle in first..first + meshlet.index_count / 3 {
                let source = plan.triangle_start + triangle;
                let local = cluster.append(triangle_indices(self.mesh, source));
                encoder.triangle(triangle, source);
                for (corner, index) in local.into_iter().enumerate() {
                    encoder.index(triangle * 3 + corner as u32, meshlet.first_vertex + index);
                }
            }
            for vertex in 0..cluster.count {
                let source = cluster.vertices[vertex as usize];
                encoder.vertex(
                    meshlet.first_vertex + vertex,
                    source,
                    vertex_record(self.mesh, source),
                );
            }
        }
        Ok(encoder.finish())
    }

    pub(super) fn finish(self) -> Result<(Aabb, [f32; 2]), Error> {
        if !self.authored
            && self.mesh.indices.is_some()
            && self
                .source_coverage
                .iter()
                .map(|word| u64::from(word.count_ones()))
                .sum::<u64>()
                != u64::from(self.mesh.vertex_count)
        {
            return Err(Error::Invalid("unused source vertices in paged geometry"));
        }
        if !valid_bounds(self.bounds) {
            return Err(Error::Invalid("geometry mesh bounds"));
        }
        Ok((self.bounds, self.uv_span))
    }
}

pub(super) fn triangle_indices(mesh: &MeshData, triangle: u32) -> [u32; 3] {
    let start = triangle * 3;
    [start, start + 1, start + 2].map(|index| match &mesh.indices {
        None => index,
        Some(Indices::U16(indices)) => u32::from(indices[index as usize]),
        Some(Indices::U32(indices)) => indices[index as usize],
    })
}

pub(super) fn vertex_record(mesh: &MeshData, vertex: u32) -> &[u8] {
    let stride = mesh.layout.stride as usize;
    &mesh.vertex_data[vertex as usize * stride..][..stride]
}

struct Cluster {
    vertices: [u32; MAX_VERTICES as usize],
    count: u32,
}

impl Default for Cluster {
    fn default() -> Self {
        Self {
            vertices: [0; MAX_VERTICES as usize],
            count: 0,
        }
    }
}

impl Cluster {
    fn count_new(&self, indices: [u32; 3]) -> u32 {
        let vertices = &self.vertices[..self.count as usize];
        indices
            .iter()
            .enumerate()
            .filter(|&(i, id)| !indices[..i].contains(id) && !vertices.contains(id))
            .count() as u32
    }

    fn append(&mut self, indices: [u32; 3]) -> [u32; 3] {
        indices.map(|source| {
            if let Some(index) = self.vertices[..self.count as usize]
                .iter()
                .position(|&id| id == source)
            {
                return index as u32;
            }
            let index = self.count;
            self.vertices[index as usize] = source;
            self.count += 1;
            index
        })
    }
}

pub(super) fn native_float(word: &[u8]) -> f32 {
    f32::from_ne_bytes([word[0], word[1], word[2], word[3]])
}
