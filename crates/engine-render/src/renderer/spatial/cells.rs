//! Authored regular-grid cell connectivity for the built-in forward pass.

mod compile;

use std::collections::BTreeMap;

use engine_core::glam::{Mat4, Vec2, Vec3};
use engine_core::{Aabb, Camera};

use crate::draw_list::DrawItem;
use crate::{NodeHandle, Scene};

use super::super::frame_encoding::FrameView;

// All traversal and screen tests are bounded independently of scene size.
const MAX_CELLS: usize = 4096;
const MAX_WALLS: usize = 256;
const OUTSIDE: usize = usize::MAX;

// Conservative floor for projected position/divide and depth interpolation
// error. The arithmetic condition in screen_point also rejects unstable
// transforms. The screen guard adds two physical pixels to this floor.
const NDC_GUARD: f32 = 0.0001;

#[derive(Clone, Copy, Debug)]
/// Regular grid in world coordinates. Cell indices start at the minimum corner.
pub struct CityCellGrid {
    /// World-space minimum of cell [0, 0, 0].
    pub origin: Vec3,
    /// Positive world-space step along each grid axis.
    pub cell_size: Vec3,
    /// Cell counts along X, Y and Z.
    pub dimensions: [u16; 3],
}

#[derive(Clone, Copy, Debug)]
/// Face of a grid cell which can be certified against actual wall geometry.
pub enum CityCellSide {
    /// Face at the minimum X coordinate.
    MinX,
    /// Face at the maximum X coordinate.
    MaxX,
    /// Face at the minimum Y coordinate.
    MinY,
    /// Face at the maximum Y coordinate.
    MaxY,
    /// Face at the minimum Z coordinate.
    MinZ,
    /// Face at the maximum Z coordinate.
    MaxZ,
}

#[derive(Clone, Copy, Debug)]
/// A requested closed face. Faces without a certified wall are open.
pub struct CityCellWall {
    /// Cell incident to the face.
    pub cell: [u16; 3],
    /// Which face of that cell the wall covers.
    pub side: CityCellSide,
    /// Ordinary static wall node. Its world-space mesh must consist of two
    /// triangles forming a rectangle which extends beyond all four face edges.
    /// Use an identity node transform and a built-in two-sided opaque material.
    pub node: NodeHandle,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
#[non_exhaustive]
/// Result of the renderer's most recent main draw-list cell query.
pub enum CityCellVisibility {
    /// No plan was installed on the scene.
    Disabled,
    /// The installed proof predates a node or resource edit.
    SceneChanged,
    /// Frame settings, hooks or scene draw paths cannot guarantee wall depth.
    UnsupportedFrame,
    /// The camera, near plane or projection could not be enclosed safely.
    UnsupportedView,
    /// A certified wall is missing from the actual main or depth draw list.
    MissingWall,
    /// The current graph and wall projection were tested.
    Applied {
        /// Main-view draw items retained after the cell query.
        passed: u32,
        /// Main-view draw items removed specifically by the cell query.
        culled: u32,
    },
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
#[non_exhaustive]
/// An invalid city cell plan. Installation leaves the previous plan intact.
pub enum CityCellError {
    /// Dimensions or coordinates exceed the supported grid.
    InvalidGrid,
    /// Too many wall definitions, or a face was specified twice.
    InvalidAdjacency,
    /// A wall is absent, has incompatible draw state or cannot prove full coverage.
    UnprovenWall(NodeHandle),
    /// The scene cannot guarantee forward depth semantics.
    UnsupportedScene,
}

impl std::fmt::Display for CityCellError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for CityCellError {}

impl CityCellSide {
    fn slot(self) -> usize {
        self as usize
    }
}

pub(crate) struct CityPlan {
    node_revision: u64,
    resource_revision: u64,
    cells: Vec<Cell>,
    exterior: Vec<usize>,
    bounds: Aabb,
    walls: Vec<Wall>,
    // Only regular static draws fully within a cell enter this map. The
    // combined bounds let one projection proof cover all its eligible draws.
    members: BTreeMap<u32, usize>,
}

struct Cell {
    bounds: Aabb,
    neighbours: [Option<usize>; 6],
    members: Aabb,
}

struct Wall {
    node: NodeHandle,
    corners: [Vec3; 4],
}

#[derive(Default)]
pub(super) struct Query {
    status: Option<CityCellVisibility>,
    visited: Vec<u64>,
    work: Vec<usize>,
    hidden: Vec<bool>,
    wall_screens: Vec<ScreenWall>,
}

impl Query {
    pub(super) fn status(&self) -> CityCellVisibility {
        self.status.unwrap_or(CityCellVisibility::Disabled)
    }

    pub(super) fn filter(
        &mut self,
        scene: &Scene,
        view: &FrameView,
        size: [u32; 2],
        supported: bool,
        draws: &mut Vec<DrawItem>,
    ) -> u32 {
        self.status = Some(self.apply(scene, view, size, supported, draws));
        match self.status() {
            CityCellVisibility::Applied { culled, .. } => culled,
            _ => 0,
        }
    }

    fn apply(
        &mut self,
        scene: &Scene,
        view: &FrameView,
        size: [u32; 2],
        supported: bool,
        draws: &mut Vec<DrawItem>,
    ) -> CityCellVisibility {
        use CityCellVisibility::*;
        let Some(plan) = scene.city_cells.as_ref() else {
            return Disabled;
        };
        if scene.instance_data_revision() != Some(plan.node_revision)
            || scene.resource_revision != plan.resource_revision
        {
            return SceneChanged;
        }
        if !supported {
            return UnsupportedFrame;
        }
        let vp = view.view_projection;
        let Some(near) = near_extent(scene.camera(), vp) else {
            return UnsupportedView;
        };
        if !contains(plan.bounds, near) {
            return UnsupportedView;
        }
        // Both the ordinary scan and M2a emit draw items in ascending arena
        // slot order here, before sorting or batching by render state.
        if !plan.walls.iter().all(|wall| {
            draws
                .binary_search_by_key(&wall.node.index(), |draw| draw.node)
                .ok()
                .is_some_and(|i| draws[i].node == wall.node.index() && draws[i].prepass.is_some())
        }) {
            return MissingWall;
        }

        self.flood(plan, near);
        self.wall_screens.clear();
        self.wall_screens.extend(
            plan.walls
                .iter()
                .filter_map(|wall| ScreenWall::new(wall, vp)),
        );

        let pixel_guard = 4.0 / size[0].min(size[1]) as f32;
        self.hidden.clear();
        let visited = &self.visited;
        let walls = &self.wall_screens;
        self.hidden
            .extend(plan.cells.iter().enumerate().map(|(index, cell)| {
                visited[index / 64] & (1 << (index % 64)) == 0
                    && !cell.members.is_empty()
                    && walls
                        .iter()
                        .any(|wall| wall.covers(cell.members, vp, pixel_guard))
            }));
        let before = draws.len();
        if !self.hidden.contains(&true) {
            return Applied {
                passed: before as u32,
                culled: 0,
            };
        }
        draws.retain(|draw| {
            plan.members
                .get(&draw.node)
                .is_none_or(|&cell| !self.hidden[cell])
        });
        Applied {
            passed: draws.len() as u32,
            culled: (before - draws.len()) as u32,
        }
    }

    fn flood(&mut self, plan: &CityPlan, near: Aabb) {
        self.visited.clear();
        self.visited.resize((plan.cells.len() + 1).div_ceil(64), 0);
        self.work.clear();
        for (index, cell) in plan.cells.iter().enumerate() {
            if overlaps(cell.bounds, near) {
                self.visit(index);
            }
        }
        let exterior = plan.cells.len();
        while let Some(index) = self.work.pop() {
            if index == exterior {
                for &cell in &plan.exterior {
                    self.visit(cell);
                }
            } else {
                for next in plan.cells[index].neighbours.into_iter().flatten() {
                    self.visit(if next == OUTSIDE { exterior } else { next });
                }
            }
        }
    }

    fn visited_at(&self, index: usize) -> bool {
        self.visited[index / 64] & (1 << (index % 64)) != 0
    }

    fn visit(&mut self, index: usize) {
        if !self.visited_at(index) {
            self.visited[index / 64] |= 1 << (index % 64);
            self.work.push(index);
        }
    }
}

fn contains(outer: Aabb, inner: Aabb) -> bool {
    outer.min.cmplt(inner.min).all() && outer.max.cmpgt(inner.max).all()
}

fn overlaps(a: Aabb, b: Aabb) -> bool {
    a.min.cmple(b.max).all() && a.max.cmpge(b.min).all()
}

fn near_extent(camera: &Camera, vp: Mat4) -> Option<Aabb> {
    let near = camera.projection.near();
    let far = camera.projection.far();
    if !(0.01..=1_000.0).contains(&near) || !far.is_finite() || far <= near {
        return None;
    }
    let determinant = vp.determinant();
    if !determinant.is_finite() || determinant == 0.0 {
        return None;
    }
    let inv = vp.inverse();
    if !inv.is_finite() || !(vp * inv).abs_diff_eq(Mat4::IDENTITY, 0.00005) {
        return None;
    }
    let mut bounds = Aabb::from_points([camera.position()]);
    // Include both sides of the nominal near plane and extra lateral extent
    // for clip precision. In perspective the camera-to-plane hull is inside
    // this AABB. Orthographic rays begin across the whole rectangle.
    for x in [-1.01, 1.01] {
        for y in [-1.01, 1.01] {
            for z in [-NDC_GUARD, NDC_GUARD] {
                let raw = inv * Vec3::new(x, y, z).extend(1.0);
                if !raw.is_finite() || raw.w <= 0.0 {
                    return None;
                }
                let at = raw.truncate() / raw.w;
                if !at.is_finite() {
                    return None;
                }
                bounds = bounds.union(&Aabb::from_points([at]));
            }
        }
    }
    let padding = Vec3::splat(0.002 + bounds.min.abs().max(bounds.max.abs()).max_element() * 1e-5);
    Some(Aabb {
        min: bounds.min - padding,
        max: bounds.max + padding,
    })
}

fn screen_point(vp: Mat4, at: Vec3) -> Option<Vec3> {
    let world = at.extend(1.0);
    let clip = vp * world;
    if !clip.is_finite() || clip.w <= 0.0 {
        return None;
    }
    let magnitude = vp.x_axis.abs() * world.x.abs()
        + vp.y_axis.abs() * world.y.abs()
        + vp.z_axis.abs() * world.z.abs()
        + vp.w_axis.abs();
    let ndc = clip.truncate() / clip.w;
    // Roundoff in both numerator and denominator must fit the guard.
    let error = (magnitude.truncate() + magnitude.w * ndc.abs()) * (32.0 * f32::EPSILON / clip.w);
    (error.max_element() < NDC_GUARD && ndc.z > NDC_GUARD && ndc.z < 1.0 - NDC_GUARD).then_some(ndc)
}

struct ScreenWall {
    sides: [(Vec2, Vec2, f32); 4],
    depth: f32,
}

impl ScreenWall {
    fn new(wall: &Wall, vp: Mat4) -> Option<Self> {
        let [a, b, c, d] = wall.corners;
        let points = [
            screen_point(vp, a)?,
            screen_point(vp, b)?,
            screen_point(vp, c)?,
            screen_point(vp, d)?,
        ];
        let xy = points.map(|p| p.truncate());
        let centre = xy.iter().copied().sum::<Vec2>() * 0.25;
        let mut sides = [(Vec2::ZERO, Vec2::ZERO, 0.0); 4];
        for (i, side) in sides.iter_mut().enumerate() {
            let edge = xy[(i + 1) % 4] - xy[i];
            let distance = edge.perp_dot(centre - xy[i]);
            if distance.abs() <= NDC_GUARD || edge.length() < 0.005 {
                return None;
            }
            *side = (xy[i], edge, distance.signum());
        }
        let depth = points.iter().fold(0.0f32, |depth, p| depth.max(p.z));
        Some(Self { sides, depth })
    }

    fn covers(&self, bounds: Aabb, vp: Mat4, pixel_guard: f32) -> bool {
        // Positive homogeneous w means projected convex combinations stay
        // inside the hull of the corners. A single full rectangle must prove
        // coverage, with strict separation in screen position and depth.
        bounds.corners().into_iter().all(|at| {
            screen_point(vp, at).is_some_and(|point| {
                point.z - self.depth > NDC_GUARD * 4.0
                    && self.sides.iter().all(|&(start, edge, sign)| {
                        let rel = point.truncate() - start;
                        // Each endpoint and query point can move by the
                        // projection guard. Bound the resulting cross error.
                        let error = 2.0
                            * NDC_GUARD
                            * (edge.abs().element_sum()
                                + rel.abs().element_sum()
                                + 4.0 * NDC_GUARD);
                        sign * edge.perp_dot(rel) > error + edge.length() * pixel_guard
                    })
            })
        })
    }
}

#[cfg(test)]
mod tests;
