//! Offline city grouping for ordinary (non-paged) scene geometry.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use engine_core::glam::{Mat3, Mat4, Vec3};
use engine_core::{Aabb, Indices, MeshData, PrimitiveTopology, VertexSemantic};

use crate::streaming::manifest::{AssetKey, Error};
use crate::{
    BlendMode, DepthCompare, MaterialHandle, MeshHandle, MeshUsage, Node, NodeHandle, Scene,
};

use super::super::super::manifest::geometry::validate_mesh;
use super::super::valid_bounds;

mod install;
mod sidecar;
mod simplify;

pub use install::CityInstall;

/// Bounds and spatial grid for deterministic offline compilation.
#[derive(Clone, Copy, Debug)]
pub struct CityOptions {
    /// Width of each axis-aligned cell in world units.
    pub cell_size: f32,
    /// Maximum temporary and retained geometry work, in bytes.
    pub max_bytes: u64,
    /// Maximum number of vertices or triangles in any one group.
    pub max_group_elements: u32,
}

impl Default for CityOptions {
    fn default() -> Self {
        Self {
            cell_size: 64.0,
            max_bytes: 256 * 1024 * 1024,
            max_group_elements: 65_536,
        }
    }
}

/// One contributing source node and its shared mesh identity, in source order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CityPlacement {
    /// Ordinal in the source scene's node iteration.
    pub node: u32,
    /// Ordinal of this mesh in first appearance order.
    pub mesh: u32,
}

/// An opaque static group with a complete full-detail and exact-coverage proxy.
#[derive(Debug)]
pub struct CityGroup {
    sources: Vec<CityPlacement>,
    origin: Vec3,
    bounds: Aabb,
    fine: Arc<MeshData>,
    proxy: Arc<MeshData>,
    distance: f32,
}

impl CityGroup {
    /// Ordered source nodes and shared mesh ordinals.
    pub fn sources(&self) -> &[CityPlacement] {
        &self.sources
    }

    /// World-space union of the contributing source bounds.
    pub fn bounds(&self) -> Aabb {
        self.bounds
    }

    /// Cell-local origin for both meshes.
    pub fn origin(&self) -> Vec3 {
        self.origin
    }

    /// Fine merged mesh.
    pub fn fine(&self) -> &MeshData {
        &self.fine
    }

    /// Reduced mesh with the same surface and vertex attribute fields.
    pub fn proxy(&self) -> &MeshData {
        &self.proxy
    }

    /// Distances are from the center of the fine mesh's bounds.
    pub fn distance(&self) -> f32 {
        self.distance
    }
}

/// Immutable offline plan. Source nodes and their mesh allocations remain owned by the scene.
#[derive(Debug)]
pub struct CityPlan {
    asset: AssetKey,
    options: CityOptions,
    fingerprint: u64,
    groups: Vec<CityGroup>,
}

impl CityPlan {
    /// Compile opted-in, immutable ordinary city geometry in a complete source scene.
    ///
    /// Keep interactive objects outside the input scene or leave their nodes on the
    /// original path using a dynamic mesh. Unknown bounds prevent grouping where
    /// overlap cannot be ruled out. Uncertain simplification leaves the source draws.
    pub fn compile(asset: AssetKey, scene: &Scene, options: CityOptions) -> Result<Self, Error> {
        let snapshot = Snapshot::new(scene, options)?;
        let mut groups = Vec::new();
        let mut retained = snapshot.bytes;
        for candidate in snapshot.groups(options) {
            if let Some(group) = build(&snapshot, &candidate, options, retained)? {
                retained += group_bytes(&group);
                groups.push(group);
            }
        }
        Ok(Self {
            asset,
            options,
            fingerprint: snapshot.fingerprint,
            groups,
        })
    }

    /// Asset revision used by the ordinary source pack.
    pub fn asset(&self) -> AssetKey {
        self.asset
    }

    /// The groups, ordered by their first source node.
    pub fn groups(&self) -> &[CityGroup] {
        &self.groups
    }
}

type Cell = [i32; 3];

struct Source<'a> {
    node: &'a Node,
    handle: NodeHandle,
    mesh: Option<&'a MeshData>,
    mesh_id: u32,
    material_id: u32,
    bounds: Option<Aabb>,
    eligible: bool,
}

struct Snapshot<'a> {
    sources: Vec<Source<'a>>,
    fingerprint: u64,
    bytes: u64,
    unknown: bool,
}

impl<'a> Snapshot<'a> {
    fn new(scene: &'a Scene, options: CityOptions) -> Result<Self, Error> {
        if !options.cell_size.is_finite() || options.cell_size <= 0.0 {
            return Err(Error::Invalid("city cell size"));
        }
        let bytes = scene.node_count() as u64 * 512;
        if bytes > options.max_bytes || scene.node_count() > 262_144 {
            return Err(Error::Limit("city source nodes"));
        }
        let mut sources = Vec::with_capacity(scene.node_count());
        let mut meshes = HashMap::<MeshHandle, (u32, Option<&MeshData>, bool)>::new();
        let mut materials = HashMap::<MaterialHandle, u32>::new();
        let mut fingerprint = Fingerprint::new();
        let mut unknown = false;
        let mut checked_mesh_bytes = 0u64;
        for (handle, node) in scene.nodes() {
            let next_mesh = meshes.len() as u32;
            let (mesh_id, mesh, supported) = if let Some(&row) = meshes.get(&node.mesh) {
                row
            } else {
                let mesh = scene.mesh(node.mesh);
                if let Some(mesh) = mesh {
                    checked_mesh_bytes = checked_mesh_bytes
                        .checked_add(mesh_bytes(mesh))
                        .filter(|&size| size <= options.max_bytes)
                        .ok_or(Error::Limit("city input mesh bytes"))?;
                    fingerprint.mesh(mesh);
                }
                let supported = mesh.is_some_and(|mesh| {
                    mesh.topology == PrimitiveTopology::TriangleList && validate_mesh(mesh).is_ok()
                });
                let row = (next_mesh, mesh, supported);
                meshes.insert(node.mesh, row);
                row
            };
            let next_material = materials.len() as u32;
            let material_id = *materials.entry(node.material).or_insert(next_material);
            let material = scene.material(node.material);
            let builtin = material.is_some_and(|m| m.shader.is_builtin());
            let transform = affine(node.transform);
            let info = scene.mesh_info(node.mesh);
            let bounds = if builtin && transform {
                source_bounds(scene, node)
            } else {
                None
            };
            let depth_order_known = material.is_some_and(|material| {
                material.render_state.depth_test
                    && material.render_state.depth_compare == DepthCompare::LessEqual
            });
            unknown |= node.visible && (bounds.is_none() || !depth_order_known);
            let determinant = Mat3::from_mat4(node.transform).determinant();
            let eligible = node.visible
                && supported
                && bounds.is_some()
                && node.immediates.is_none()
                && node.instances.is_none()
                && node.lod.is_none()
                && node.tint.to_array().into_iter().all(f32::is_finite)
                && info.is_some_and(|info| info.usage == MeshUsage::Static)
                && determinant.is_finite()
                && determinant > 0.0
                && scene.cooked_material(node.material).is_none()
                && material.is_some_and(|m| {
                    let state = m.render_state;
                    builtin
                        && state.blend == BlendMode::Opaque
                        && state.depth_test
                        && state.depth_write
                        && state.depth_compare == DepthCompare::LessEqual
                        && state.color_write
                        && m.raw_bind_group.is_none()
                        && m.buffers.is_empty()
                        && m.pbr_params()
                            .map(|p| p.alpha_cutoff)
                            .or_else(|| m.standard_params().map(|p| p.alpha_cutoff))
                            == Some(0.0)
                });
            fingerprint.words([
                mesh_id,
                material_id,
                u32::from(eligible),
                u32::from(node.visible),
            ]);
            fingerprint.words([u32::from(node.cull), u32::from(node.cast_shadows)]);
            fingerprint.floats(node.transform.to_cols_array());
            fingerprint.floats(node.tint.to_array());
            if let Some(bounds) = bounds.filter(|&b| valid_bounds(b)) {
                fingerprint.floats(bounds.min.to_array());
                fingerprint.floats(bounds.max.to_array());
            }
            sources.push(Source {
                node,
                handle,
                mesh,
                mesh_id,
                material_id,
                bounds,
                eligible,
            });
        }
        Ok(Self {
            sources,
            fingerprint: fingerprint.0,
            bytes,
            unknown,
        })
    }

    fn groups(&self, options: CityOptions) -> Vec<Candidate> {
        if self.unknown {
            return Vec::new();
        }
        let mut cells = BTreeMap::<Cell, Vec<(usize, Aabb)>>::new();
        let mut spanning = Vec::new();
        for (seq, source) in self.sources.iter().enumerate() {
            if !source.node.visible {
                continue;
            }
            let Some(bounds) = source.bounds.filter(|&b| valid_bounds(b)) else {
                continue;
            };
            let start = cell(bounds.min, options.cell_size);
            let end = cell(bounds.max, options.cell_size);
            if let (Some(key), true) = (start, start == end) {
                cells.entry(key).or_default().push((seq, bounds));
            } else {
                spanning.push(bounds);
            }
        }
        let mut groups = Vec::new();
        // A bounded comparison budget leaves the rest of the scene on its original path.
        let mut comparisons = 4_000_000usize;
        for (key, ids) in cells {
            let needed = ids
                .len()
                .saturating_mul(ids.len().saturating_add(spanning.len()));
            if needed > comparisons {
                continue;
            }
            comparisons -= needed;
            let origin = Vec3::from_array(key.map(|x| x as f32 * options.cell_size));
            let mut by_state = BTreeMap::new();
            for &(seq, bounds) in &ids {
                let source = &self.sources[seq];
                if !source.eligible {
                    continue;
                }
                let Some(mesh) = source.mesh else {
                    continue;
                };
                if ids
                    .iter()
                    .any(|&(other, other_bounds)| other != seq && overlaps(bounds, other_bounds))
                    || spanning.iter().any(|&other| overlaps(bounds, other))
                {
                    continue;
                }
                let node = source.node;
                by_state
                    .entry((
                        source.material_id,
                        mesh.layout.stride,
                        node.tint.to_array().map(f32::to_bits),
                        node.cull,
                        node.cast_shadows,
                    ))
                    .or_insert_with(Vec::new)
                    .push(seq);
            }
            groups.extend(
                by_state
                    .into_values()
                    .filter(|ids| ids.len() >= 2)
                    .map(|ids| Candidate { ids, origin }),
            );
        }
        groups.sort_unstable_by_key(|group| group.ids[0]);
        groups
    }
}

struct Candidate {
    ids: Vec<usize>,
    origin: Vec3,
}

fn source_bounds(scene: &Scene, node: &Node) -> Option<Aabb> {
    fn world(scene: &Scene, mesh: MeshHandle, transform: Mat4) -> Option<Aabb> {
        let info = scene.mesh_info(mesh)?;
        let bounds = if info.usage == MeshUsage::Dynamic {
            scene.mesh(mesh)?.bounds()
        } else {
            info.bounds
        };
        let bounds = bounds.transformed(&transform);
        valid_bounds(bounds).then_some(bounds)
    }

    let mut bounds = Aabb::EMPTY;
    let levels = node.lod.as_ref().map_or(&[][..], |lod| lod.levels());
    let instances = node.instances.as_deref();
    if levels.len() > 16 || instances.is_some_and(|rows| rows.len() > 128) {
        return None;
    }
    for mesh in std::iter::once(node.mesh).chain(levels.iter().map(|level| level.mesh)) {
        if let Some(instances) = instances {
            for instance in instances {
                let transform = node.transform * instance.transform;
                if !affine(transform) {
                    return None;
                }
                bounds = bounds.union(&world(scene, mesh, transform)?);
            }
        } else {
            bounds = bounds.union(&world(scene, mesh, node.transform)?);
        }
    }
    Some(bounds)
}

fn overlaps(a: Aabb, b: Aabb) -> bool {
    a.min.cmple(b.max).all() && b.min.cmple(a.max).all()
}

fn cell(point: Vec3, size: f32) -> Option<Cell> {
    let coords = point
        .to_array()
        .map(|value| (f64::from(value) / f64::from(size)).floor());
    coords
        .iter()
        .all(|&c| c.abs() <= 1_048_576.0)
        .then(|| coords.map(|value| value as i32))
}

fn affine(transform: Mat4) -> bool {
    transform.is_finite() && transform.row(3).to_array() == [0.0, 0.0, 0.0, 1.0]
}

fn mesh_bytes(mesh: &MeshData) -> u64 {
    mesh.vertex_data.len() as u64
        + mesh
            .indices
            .as_ref()
            .map_or(0, |indices| indices.as_bytes().len() as u64)
}

fn group_bytes(group: &CityGroup) -> u64 {
    mesh_bytes(&group.fine) + mesh_bytes(&group.proxy) + group.sources.len() as u64 * 32 + 256
}

fn build(
    snapshot: &Snapshot<'_>,
    candidate: &Candidate,
    options: CityOptions,
    retained: u64,
) -> Result<Option<CityGroup>, Error> {
    let rows = candidate.ids.iter().map(|&seq| {
        let row = snapshot
            .sources
            .get(seq)
            .ok_or(Error::Invalid("city source ordinal"))?;
        let mesh = row.mesh.ok_or(Error::Invalid("city source mesh"))?;
        let bounds = row.bounds.ok_or(Error::Invalid("city source bounds"))?;
        Ok::<_, Error>((seq, row, mesh, bounds))
    });
    let (_, _, first, _) = rows
        .clone()
        .next()
        .ok_or(Error::Invalid("empty city group"))??;
    let layout = first.layout.clone();
    let stride = layout.stride as usize;
    let cap = u64::from(options.max_group_elements.min(262_144));
    let mut vertices = 0u64;
    let mut triangles = 0u64;
    for row in rows.clone() {
        let (_, _, mesh, _) = row?;
        if mesh.layout != layout {
            return Ok(None);
        }
        vertices += u64::from(mesh.vertex_count);
        triangles += mesh.triangle_count() as u64;
        if vertices > cap || triangles > cap {
            return Ok(None);
        }
        let working = vertices * 384 + triangles * 256;
        if retained.saturating_add(working) > options.max_bytes {
            return Ok(None);
        }
    }

    let mut welded = HashMap::<[u8; 64], u32>::with_capacity(vertices as usize);
    let mut records = Vec::with_capacity(vertices as usize * stride);
    let mut fine = Vec::with_capacity(triangles as usize * 3);
    let mut proxy = Vec::with_capacity(triangles as usize * 3);
    let mut bounds = Aabb::EMPTY;
    let mut sources = Vec::with_capacity(candidate.ids.len());
    for row in rows {
        let (seq, row, mesh, source_bounds) = row?;
        let mut indices = Vec::with_capacity(mesh.vertex_count as usize);
        let transform = row.node.transform;
        let linear = Mat3::from_mat4(transform);
        let [x, y, z] = [linear.x_axis, linear.y_axis, linear.z_axis];
        // For positive determinants the shader uses det(M) times M^-T. The
        // factor is shared across each triangle and retains its normal field.
        let normal = Mat3::from_cols(y.cross(z), z.cross(x), x.cross(y));
        let tangent = mesh
            .layout
            .find(VertexSemantic::Tangent)
            .map(|t| t.offset as usize);
        for source in mesh.vertex_data.chunks_exact(stride) {
            let mut record = [0; 64];
            record[..stride].copy_from_slice(source);
            let position = read_vec3(source, 0)?;
            let world = transform.transform_point3(position);
            let [px, py, pz] = position.to_array().map(f64::from);
            let exact_world = [0, 1, 2].map(|axis| {
                let [x, y, z, w] = transform.row(axis).to_array().map(f64::from);
                x * px + y * py + z * pz + w
            });
            let local = world - candidate.origin;
            if !local.is_finite()
                || local + candidate.origin != world
                || exact_world != world.to_array().map(f64::from)
            {
                return Ok(None);
            }
            write_vec3(&mut record[..stride], 0, local)?;
            let n = normal * read_vec3(source, 12)?;
            if !n.is_finite() {
                return Ok(None);
            }
            write_vec3(&mut record[..stride], 12, n)?;
            if let Some(offset) = tangent {
                let t = linear * read_vec3(source, offset)?;
                if !t.is_finite() {
                    return Ok(None);
                }
                write_vec3(&mut record[..stride], offset, t)?;
            }
            let index = *welded.entry(record).or_insert_with(|| {
                let index = (records.len() / stride) as u32;
                records.extend_from_slice(&record[..stride]);
                index
            });
            indices.push(index);
        }
        let triangles: Vec<_> = mesh
            .triangles()
            .map(|tri| tri.map(|i| indices[i as usize]))
            .collect();
        fine.extend(triangles.iter().flatten().copied());
        // Do not simplify across two source objects, even when records weld.
        simplify::append_proxy(&records, stride, triangles, &mut proxy);
        sources.push(CityPlacement {
            node: seq as u32,
            mesh: row.mesh_id,
        });
        bounds = bounds.union(&source_bounds);
    }
    let fine = compact(&records, layout.clone(), fine)?;
    let proxy = if proxy.len() == fine.element_count() {
        Arc::clone(&fine)
    } else {
        let proxy = compact(&records, layout, proxy)?;
        if fine.bounds() != proxy.bounds() {
            return Ok(None);
        }
        proxy
    };
    let radius = bounds.half_extents().length();
    // The certified proxy's object-space geometric error is zero. Keep a
    // distance from the outside of the cell anyway, with room for hysteresis.
    let distance = (options.cell_size.max(radius * 2.0)) / (1.0 - crate::DEFAULT_LOD_HYSTERESIS);
    if !distance.is_finite() || distance <= 0.0 {
        return Ok(None);
    }
    Ok(Some(CityGroup {
        sources,
        origin: candidate.origin,
        bounds,
        fine,
        proxy,
        distance,
    }))
}

fn compact(
    records: &[u8],
    layout: engine_core::VertexLayout,
    mut indices: Vec<u32>,
) -> Result<Arc<MeshData>, Error> {
    let stride = layout.stride as usize;
    let mut map = vec![u32::MAX; records.len() / stride];
    let mut bytes = Vec::new();
    for index in &mut indices {
        let old = *index as usize;
        if map[old] == u32::MAX {
            map[old] = (bytes.len() / stride) as u32;
            bytes.extend_from_slice(&records[old * stride..][..stride]);
        }
        *index = map[old];
    }
    Ok(Arc::new(MeshData::new(
        layout,
        bytes,
        Some(Indices::compact(indices, PrimitiveTopology::TriangleList)),
        PrimitiveTopology::TriangleList,
    )?))
}

fn read_vec3(bytes: &[u8], offset: usize) -> Result<Vec3, Error> {
    let words = bytes
        .get(offset..)
        .and_then(|bytes| bytes.as_chunks::<4>().0.first_chunk::<3>())
        .ok_or(Error::Invalid("city input vertex field"))?;
    Ok(Vec3::from_array(words.map(f32::from_ne_bytes)))
}

fn write_vec3(bytes: &mut [u8], offset: usize, value: Vec3) -> Result<(), Error> {
    let words = bytes
        .get_mut(offset..)
        .and_then(|bytes| bytes.as_chunks_mut::<4>().0.first_chunk_mut::<3>())
        .ok_or(Error::Invalid("city output vertex field"))?;
    *words = value.to_array().map(f32::to_ne_bytes);
    Ok(())
}

struct Fingerprint(u64);

impl Fingerprint {
    fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }

    fn words(&mut self, words: impl IntoIterator<Item = u32>) {
        self.bytes(words.into_iter().flat_map(u32::to_le_bytes));
    }

    fn bytes(&mut self, bytes: impl IntoIterator<Item = u8>) {
        for byte in bytes {
            self.0 = (self.0 ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
        }
    }

    fn floats<const N: usize>(&mut self, values: [f32; N]) {
        self.words(values.map(f32::to_bits));
    }

    fn mesh(&mut self, mesh: &MeshData) {
        self.words([
            mesh.layout.stride,
            mesh.vertex_count,
            mesh.element_count() as u32,
        ]);
        self.words(
            mesh.vertex_data
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(u32::from_ne_bytes),
        );
        if let Some(indices) = &mesh.indices {
            self.words(indices.iter());
        }
    }
}
