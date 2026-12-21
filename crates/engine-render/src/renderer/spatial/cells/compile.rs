//! Offline work over CPU scene data, with no GPU allocations or readbacks.

use std::collections::{BTreeMap, BTreeSet};

use engine_core::glam::{Mat4, Vec3};
use engine_core::{Aabb, MeshData, PrimitiveTopology, VertexFormat, VertexSemantic};

use crate::{CullMode, DepthCompare, Material, MeshHandle, MeshUsage, Node, Scene};

use super::{
    Cell, CityCellError, CityCellGrid, CityCellWall, CityPlan, MAX_CELLS, MAX_WALLS, OUTSIDE, Wall,
    contains,
};

impl CityPlan {
    pub(crate) fn compile(
        scene: &Scene,
        grid: CityCellGrid,
        walls: &[CityCellWall],
    ) -> Result<Self, CityCellError> {
        use CityCellError::*;
        let node_revision = scene.instance_data_revision().ok_or(UnsupportedScene)?;
        let resource_revision = scene.resource_revision;
        if resource_revision == u64::MAX
            || scene.cooked.is_some()
            || !scene
                .materials
                .iter()
                .all(|(_, _, entry)| compatible_material(&entry.material))
        {
            return Err(UnsupportedScene);
        }
        if walls.len() > MAX_WALLS {
            return Err(InvalidAdjacency);
        }

        let [width, height, depth] = grid.dimensions.map(usize::from);
        let count = width
            .checked_mul(height)
            .and_then(|area| area.checked_mul(depth));
        let Some(count) = count.filter(|count| (1..=MAX_CELLS).contains(count)) else {
            return Err(InvalidGrid);
        };
        let bounds = Aabb {
            min: grid.origin,
            max: grid_point(grid, grid.dimensions),
        };
        if !bounds.min.is_finite()
            || !bounds.max.is_finite()
            || bounds.min.abs().max(bounds.max.abs()).max_element() > 10_000.0
            || !grid.cell_size.cmpge(Vec3::splat(0.05)).all()
        {
            return Err(InvalidGrid);
        }

        let mut cells = Vec::with_capacity(count);
        for z in 0..grid.dimensions[2] {
            for y in 0..grid.dimensions[1] {
                for x in 0..grid.dimensions[0] {
                    let coord = [x, y, z];
                    let neighbours = std::array::from_fn(|side| {
                        let mut adjacent = coord;
                        let axis = side / 2;
                        if side % 2 == 0 {
                            adjacent[axis] = coord[axis].checked_sub(1)?;
                        } else {
                            adjacent[axis] += 1;
                        }
                        cell_index(grid, adjacent)
                    });
                    cells.push(Cell {
                        bounds: Aabb {
                            min: grid_point(grid, coord),
                            max: grid_point(grid, [x + 1, y + 1, z + 1]),
                        },
                        neighbours: neighbours.map(|index| Some(index.unwrap_or(OUTSIDE))),
                        members: Aabb::EMPTY,
                    });
                }
            }
        }

        let mut proven = BTreeMap::new();
        for &wall in walls {
            let cell = cell_index(grid, wall.cell).ok_or(InvalidAdjacency)?;
            let side = wall.side.slot();
            let adjacent = cells[cell].neighbours[side].ok_or(InvalidAdjacency)?;
            let corners =
                wall_corners(scene, cells[cell].bounds, wall).ok_or(UnprovenWall(wall.node))?;
            cells[cell].neighbours[side] = None;
            if adjacent != OUTSIDE {
                cells[adjacent].neighbours[side ^ 1] = None;
            }
            proven.insert(
                wall.node.index(),
                Wall {
                    node: wall.node,
                    corners,
                },
            );
        }

        let exterior = cells
            .iter()
            .enumerate()
            .filter_map(|(index, cell)| cell.neighbours.contains(&Some(OUTSIDE)).then_some(index))
            .collect();
        let mut members = BTreeMap::new();
        let mut checked_meshes = BTreeSet::new();
        let mut rejected_meshes = BTreeSet::new();
        for (index, _, node) in scene.nodes.iter() {
            if proven.contains_key(&index)
                || !regular_node(node)
                || !scene.material(node.material).is_some_and(opaque_depth)
            {
                continue;
            }
            let mesh_key = (node.mesh.index(), node.mesh.generation());
            if !checked_meshes.contains(&mesh_key) && !rejected_meshes.contains(&mesh_key) {
                if verified_mesh(scene, node.mesh).is_some() {
                    checked_meshes.insert(mesh_key);
                } else {
                    rejected_meshes.insert(mesh_key);
                }
            }
            if !checked_meshes.contains(&mesh_key) {
                continue;
            }
            let Some(info) = scene.mesh_info(node.mesh) else {
                continue;
            };
            let position = node.transform.w_axis.truncate();
            let coordinate = info
                .bounds
                .min
                .abs()
                .max(info.bounds.max.abs())
                .max(position.abs());
            if coordinate.max_element() > 10_000.0 {
                continue;
            }
            // Include floating point evaluation of the instance translation.
            let padding = Vec3::splat(0.001 + coordinate.max_element() * 1e-5);
            let world = Aabb {
                min: info.bounds.min + position - padding,
                max: info.bounds.max + position + padding,
            };
            let approximate = ((world.center() - grid.origin) / grid.cell_size).floor();
            if !approximate.is_finite() || !approximate.cmpge(Vec3::ZERO).all() {
                continue;
            }
            let Some(cell) = cell_index(grid, approximate.to_array().map(|c| c as u16)) else {
                continue;
            };
            // The quotient only proposes a cell. Its actual bounds decide.
            if contains(cells[cell].bounds, world) {
                cells[cell].members = cells[cell].members.union(&world);
                members.insert(index, cell);
            }
        }

        Ok(Self {
            node_revision,
            resource_revision,
            cells,
            exterior,
            bounds,
            walls: proven.into_values().collect(),
            members,
        })
    }
}

fn grid_point(grid: CityCellGrid, at: [u16; 3]) -> Vec3 {
    grid.origin + grid.cell_size * Vec3::from_array(at.map(f32::from))
}

fn cell_index(grid: CityCellGrid, coord: [u16; 3]) -> Option<usize> {
    let [width, height, depth] = grid.dimensions;
    let [x, y, z] = coord;
    (x < width && y < height && z < depth).then(|| {
        (usize::from(z) * usize::from(height) + usize::from(y)) * usize::from(width)
            + usize::from(x)
    })
}

fn regular_node(node: &Node) -> bool {
    node.visible
        && node.cull
        && node.instances.is_none()
        && node.lod.is_none()
        && node.immediates.is_none()
        && node.transform.is_finite()
        && node.transform.x_axis == Mat4::IDENTITY.x_axis
        && node.transform.y_axis == Mat4::IDENTITY.y_axis
        && node.transform.z_axis == Mat4::IDENTITY.z_axis
        && node.transform.w_axis.w == 1.0
}

fn compatible_material(material: &Material) -> bool {
    material.shader.is_builtin()
        && material.raw_bind_group.is_none()
        && material.render_state.depth_test
        && matches!(
            material.render_state.depth_compare,
            DepthCompare::Less | DepthCompare::LessEqual
        )
}

fn opaque_depth(material: &Material) -> bool {
    let state = material.render_state;
    !state.blend.is_blended()
        && state.depth_write
        && state.color_write
        && state.depth_compare == DepthCompare::LessEqual
        && material
            .pbr_params()
            .map(|params| params.alpha_cutoff)
            .or_else(|| material.standard_params().map(|params| params.alpha_cutoff))
            .is_some_and(|cutoff| cutoff <= 0.0)
}

fn verified_mesh(scene: &Scene, handle: MeshHandle) -> Option<&MeshData> {
    let info = scene.mesh_info(handle)?;
    let position = info.layout.find(VertexSemantic::Position)?;
    if info.usage != MeshUsage::Static
        || info.topology != PrimitiveTopology::TriangleList
        || position.shader_location != 0
        || position.format != VertexFormat::Float32x3
        || info.bounds.is_empty()
    {
        return None;
    }
    let mesh = scene.mesh(handle)?;
    mesh.positions().all(Vec3::is_finite).then_some(mesh)
}

fn wall_corners(scene: &Scene, cell: Aabb, wall: CityCellWall) -> Option<[Vec3; 4]> {
    let node = scene.node(wall.node)?;
    if !node.visible
        || node.transform != Mat4::IDENTITY
        || node.lod.is_some()
        || node.instances.is_some()
        || node.immediates.is_some()
    {
        return None;
    }
    let material = scene.material(node.material)?;
    if !opaque_depth(material) || material.render_state.cull != CullMode::None {
        return None;
    }
    let mesh = verified_mesh(scene, node.mesh)?;
    let mut count = mesh.vertex_count as usize;
    if let Some(indices) = &mesh.indices {
        count = indices.len();
    }
    if count != 6 || mesh.vertex_count > 6 {
        return None;
    }

    let axis = wall.side.slot() / 2;
    let u = (axis + 1) % 3;
    let v = (axis + 2) % 3;
    let plane = if wall.side.slot().is_multiple_of(2) {
        cell.min[axis]
    } else {
        cell.max[axis]
    };
    // Use the bounds of the actually referenced vertices.
    let mut vertices = [Vec3::ZERO; 6];
    for (i, vertex) in vertices.iter_mut().enumerate() {
        let index = mesh
            .indices
            .as_ref()
            .map_or(Some(i as u32), |indices| indices.get(i))?;
        *vertex = mesh.positions().nth(index as usize)?;
        if vertex[axis] != plane {
            return None;
        }
    }
    let bounds = Aabb::from_points(vertices);
    let margin = 0.001 + bounds.min.abs().max(bounds.max.abs()).max_element() * 1e-5;
    if !contains_on_face(bounds, cell, u, v, margin) {
        return None;
    }
    let mut corners = [bounds.min; 4];
    corners[1][u] = bounds.max[u];
    corners[2][u] = bounds.max[u];
    corners[2][v] = bounds.max[v];
    corners[3][v] = bounds.max[v];
    let corner = |vertex| {
        corners
            .iter()
            .position(|&point| point == vertex)
            .map(|i| 1u8 << i)
    };
    let first = corner(vertices[0])? | corner(vertices[1])? | corner(vertices[2])?;
    let second = corner(vertices[3])? | corner(vertices[4])? | corner(vertices[5])?;
    // Two distinct nondegenerate triangles sharing either diagonal cover
    // the whole rectangle, independent of either triangle's winding.
    let shared = first & second;
    (first | second == 0b1111 && matches!(shared, 0b0101 | 0b1010)).then_some(corners)
}

fn contains_on_face(outer: Aabb, inner: Aabb, u: usize, v: usize, margin: f32) -> bool {
    [u, v].into_iter().all(|axis| {
        outer.min[axis] < inner.min[axis] - margin && outer.max[axis] > inner.max[axis] + margin
    })
}
