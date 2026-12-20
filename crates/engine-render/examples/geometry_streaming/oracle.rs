//! Independent checks for indexed geometry and hierarchy cuts used by desktop acceptance.

#[cfg(test)]
use std::collections::BTreeSet;
#[cfg(test)]
use std::error::Error;
#[cfg(test)]
use std::ops::Range;

use engine_core::math::Mat4;
#[cfg(test)]
use engine_core::math::Vec3;
#[cfg(test)]
use engine_core::{Aabb, VertexSemantic};
#[cfg(test)]
use engine_render::streaming::Pack;
use engine_render::streaming::geometry::{GeometryIndex, GeometryNode};
#[cfg(test)]
use engine_render::streaming::geometry::{GeometryLimits, GeometryPage};
#[cfg(test)]
use engine_render::streaming::manifest::{AssetKey, AssetManifest, MANIFEST_KIND};

#[cfg(test)]
pub(super) type Result<T> = std::result::Result<T, Box<dyn Error>>;

/// Open the geometry metadata for a single scene pack without reading any part bodies.
#[cfg(test)]
pub(super) fn read_index(pack: &Pack) -> Result<(AssetKey, GeometryIndex)> {
    let mut manifests = pack
        .entries()
        .iter()
        .filter(|entry| entry.key.kind == MANIFEST_KIND && entry.key.part == 0);
    let entry = manifests.next().ok_or("pack contains no asset manifest")?;
    if manifests.next().is_some() {
        return Err("pack contains more than one asset manifest".into());
    }
    let asset = AssetKey {
        asset: entry.key.asset,
        revision: entry.key.revision,
    };
    let limits = GeometryLimits::default();
    let manifest = AssetManifest::read(pack, asset, limits.manifest)?;
    let reference = manifest.geometry.ok_or("asset contains no geometry")?;
    Ok((asset, GeometryIndex::read(pack, asset, reference, limits)?))
}

#[cfg(test)]
pub(super) struct InspectedPage {
    pub(super) vertices: Vec<Vec3>,
    pub(super) vertex_bytes: Vec<u8>,
    pub(super) vertex_remap: Vec<u32>,
    pub(super) triangle_remap: Vec<u32>,
    pub(super) indices: Vec<u32>,
    pub(super) ranges: Vec<Range<usize>>,
}

/// Check the exact ranges the renderer may issue as separate or coalesced indexed draws.
#[cfg(test)]
pub(super) fn inspect_page(pack: &Pack, index: &GeometryIndex, part: u32) -> Result<InspectedPage> {
    let page = GeometryPage::read(pack, index, part)?;
    let vertex_remap = page.source_vertices().to_vec();
    let triangle_remap = page.source_triangles().to_vec();
    let (mut vertex_bytes, meshlets) = page.into_upload();
    let desc = &index.pages()[part as usize - 1];
    let node = &index.nodes()[desc.node as usize];
    let layout = &index.meshes()[node.mesh as usize].info.layout;
    let stride = layout.stride as usize;
    let position = layout
        .attributes
        .iter()
        .find(|attr| attr.semantic == VertexSemantic::Position)
        .ok_or("missing position attribute")?
        .offset as usize;
    let vertex_end = usize::try_from(desc.vertex_bytes)?;
    let index_count = desc.index_count as usize;
    if vertex_bytes.len() != vertex_end + index_count * 4
        || vertex_end != vertex_remap.len() * stride
        || triangle_remap.len() * 3 != index_count
        || meshlets.len() != desc.meshlets as usize
    {
        return Err(format!("part {part} has mismatched slab sizes").into());
    }
    let indices = vertex_bytes[vertex_end..]
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect::<Vec<_>>();
    vertex_bytes.truncate(vertex_end);
    let vertices = vertex_bytes
        .chunks_exact(stride)
        .map(|record| {
            let position = std::array::from_fn(|axis| {
                let start = position + axis * 4;
                f32::from_le_bytes(record[start..start + 4].try_into().unwrap())
            });
            Vec3::from_array(position)
        })
        .collect::<Vec<_>>();
    let mut ranges = Vec::with_capacity(meshlets.len());
    let (mut next_vertex, mut next_index) = (0, 0);
    for meshlet in meshlets {
        let vertex_span = meshlet.first_vertex as usize
            ..meshlet.first_vertex as usize + meshlet.vertex_count as usize;
        let index_span = meshlet.first_index as usize
            ..meshlet.first_index as usize + meshlet.index_count as usize;
        if vertex_span.start != next_vertex
            || !(1..=64).contains(&vertex_span.len())
            || index_span.start != next_index
            || index_span.is_empty()
            || index_span.len() > 126 * 3
            || index_span.len() % 3 != 0
            || vertex_span.end > vertices.len()
            || index_span.end > indices.len()
        {
            return Err(format!("part {part} has a nonconsecutive meshlet range").into());
        }
        let mut used = BTreeSet::new();
        for &element in &indices[index_span.clone()] {
            if !vertex_span.contains(&(element as usize)) {
                return Err(format!("part {part} index {element} escapes its meshlet").into());
            }
            used.insert(element);
        }
        let bounds = vertices[vertex_span.clone()]
            .iter()
            .fold(Aabb::EMPTY, |bounds, &v| Aabb {
                min: bounds.min.min(v),
                max: bounds.max.max(v),
            });
        if used.len() != vertex_span.len() || bounds != meshlet.bounds {
            return Err(
                format!("part {part} meshlet has unused vertices or invalid bounds").into(),
            );
        }
        next_vertex = vertex_span.end;
        next_index = index_span.end;
        ranges.push(index_span);
    }
    if next_vertex != vertices.len() || next_index != indices.len() {
        return Err(format!("part {part} meshlets do not cover both slabs").into());
    }
    Ok(InspectedPage {
        vertices,
        vertex_bytes,
        vertex_remap,
        triangle_remap,
        indices,
        ranges,
    })
}

/// Use a part bitmap and verify every authored root-to-leaf path independently.
/// Every path must cross one active node and a node must contribute all of its parts.
#[cfg(test)]
pub(super) fn validate_cut(index: &GeometryIndex, mesh: u32, parts: &[u32]) -> Result<()> {
    let roots = index.roots(mesh).ok_or("unknown mesh")?;
    let mut unseen = parts.iter().copied().collect::<BTreeSet<_>>();
    if unseen.len() != parts.len() {
        return Err("cut repeats a part".into());
    }
    let mut pending = roots.map(|id| (id, 0)).collect::<Vec<_>>();
    while let Some((id, ancestors)) = pending.pop() {
        let node = &index.nodes()[id as usize];
        let count = node
            .parts
            .clone()
            .filter(|part| unseen.remove(part))
            .count();
        if count != 0 && count != node.parts.len() {
            return Err("cut splits a node's pages".into());
        }
        let hits = ancestors + u32::from(count != 0);
        if hits > 1 || (node.children.is_empty() && hits != 1) {
            return Err("cut does not cover each path once".into());
        }
        pending.extend(node.children.clone().map(|child| (child, hits)));
    }
    if !unseen.is_empty() {
        return Err("cut contains parts outside this mesh".into());
    }
    Ok(())
}

/// Refine only when every immediate child has every part available.
#[cfg(test)]
pub(super) fn select_cut(
    index: &GeometryIndex,
    mesh: u32,
    resident: &BTreeSet<u32>,
    wanted: impl Fn(u32, &GeometryNode) -> bool,
) -> Result<Vec<u32>> {
    fn visit(
        nodes: &[GeometryNode],
        id: u32,
        resident: &BTreeSet<u32>,
        wanted: &impl Fn(u32, &GeometryNode) -> bool,
        output: &mut Vec<u32>,
    ) {
        let node = &nodes[id as usize];
        let complete_children = node.children.clone().all(|child| {
            nodes[child as usize]
                .parts
                .clone()
                .all(|part| resident.contains(&part))
        });
        if !node.children.is_empty() && complete_children && wanted(id, node) {
            for child in node.children.clone() {
                visit(nodes, child, resident, wanted, output);
            }
        } else {
            output.extend(node.parts.clone());
        }
    }
    let mut output = Vec::new();
    for root in index.roots(mesh).ok_or("unknown mesh")? {
        if !index.nodes()[root as usize]
            .parts
            .clone()
            .all(|part| resident.contains(&part))
        {
            return Ok(Vec::new());
        }
        visit(index.nodes(), root, resident, &wanted, &mut output);
    }
    validate_cut(index, mesh, &output)?;
    Ok(output)
}

/// Compare the number of triangles at a patch with the count at its terminal cut.
pub(super) fn demand_sizes(index: &GeometryIndex) -> Vec<f64> {
    fn count_leaves(id: u32, index: &GeometryIndex, sizes: &mut [f64]) -> u64 {
        let node = &index.nodes()[id as usize];
        let here = node
            .parts
            .clone()
            .map(|part| u64::from(index.pages()[part as usize - 1].index_count / 3))
            .sum();
        let finest = if node.children.is_empty() {
            here
        } else {
            node.children
                .clone()
                .map(|child| count_leaves(child, index, sizes))
                .sum()
        };
        sizes[id as usize] = if node.error > 0.0 {
            f64::from(node.error)
        } else if finest > here {
            let extents: [f64; 3] = std::array::from_fn(|i| {
                f64::from(node.bounds.max[i]) - f64::from(node.bounds.min[i])
            });
            extents
                .into_iter()
                .map(|edge| edge * edge)
                .sum::<f64>()
                .sqrt()
        } else {
            0.0
        };
        finest
    }
    let mut sizes = vec![0.0; index.nodes().len()];
    for mesh in 0..index.meshes().len() as u32 {
        for root in index.roots(mesh).unwrap() {
            count_leaves(root, index, &mut sizes);
        }
    }
    sizes
}

#[cfg(test)]
pub(super) fn projected_error(
    node: &GeometryNode,
    model_view: Mat4,
    projection: Mat4,
    extent: [u32; 2],
    perspective_near: Option<f64>,
    bias: f64,
) -> f64 {
    projected_size(
        node,
        f64::from(node.error),
        model_view,
        projection,
        extent,
        perspective_near,
        bias,
    )
}

/// Project error using transformed center/radii intervals over the box rather than walking corners.
pub(super) fn projected_size(
    node: &GeometryNode,
    demand_size: f64,
    model_view: Mat4,
    projection: Mat4,
    extent: [u32; 2],
    perspective_near: Option<f64>,
    bias: f64,
) -> f64 {
    if demand_size == 0.0 {
        return 0.0;
    }
    let matrix = model_view
        .to_cols_array_2d()
        .map(|column| column.map(f64::from));
    let rows = std::array::from_fn::<_, 3, _>(|i| [matrix[0][i], matrix[1][i], matrix[2][i]]);
    let max_row = rows
        .iter()
        .map(|row| row.iter().map(|v| v.abs()).sum())
        .fold(0.0, f64::max);
    let max_col = matrix[..3]
        .iter()
        .map(|col| col[..3].iter().map(|v| v.abs()).sum())
        .fold(0.0, f64::max);
    let scale_x = f64::from(extent[0]) * f64::from(projection.x_axis.x).abs();
    let scale_y = f64::from(extent[1]) * f64::from(projection.y_axis.y).abs();
    let error = demand_size * (max_row * max_col).sqrt() * scale_x.max(scale_y) * bias / 2.0;
    let Some(near) = perspective_near else {
        return error;
    };
    let min = node.bounds.min.to_array().map(f64::from);
    let max = node.bounds.max.to_array().map(f64::from);
    let midpoint = std::array::from_fn::<_, 3, _>(|i| (min[i] + max[i]) / 2.0);
    let radii = std::array::from_fn::<_, 3, _>(|i| (max[i] - min[i]) / 2.0);
    let center = std::array::from_fn::<_, 3, _>(|i| {
        matrix[3][i]
            + rows[i]
                .iter()
                .zip(midpoint)
                .map(|(axis, v)| axis * v)
                .sum::<f64>()
    });
    let support = rows.map(|row| {
        row.iter()
            .zip(radii)
            .map(|(axis, r)| axis.abs() * r)
            .sum::<f64>()
    });
    let depth = -center[2] - support[2];
    if depth <= near {
        return f64::INFINITY;
    }
    let x = (center[0].abs() + support[0]) / depth;
    let y = (center[1].abs() + support[1]) / depth;
    (error / depth) * (1.0 + x * x + y * y).sqrt()
}
