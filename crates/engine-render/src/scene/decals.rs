//! Decal geometry clipped onto a static receiver in the projector's unit box.

use engine_core::glam::{Mat4, Vec3, Vec4};
use engine_core::{Color, MeshData, StandardVertex};

use super::{MeshUsage, Scene};
use crate::error::SceneError;
use crate::handle::{MaterialHandle, MeshHandle, NodeHandle, Scoped, TextureHandle};
use crate::material::{BlendMode, CullMode, DepthCompare, FrontFace, Material, RenderState};

const MAX_SOURCE_TRIANGLES: usize = 262_144;
const MAX_SOURCE_VERTICES: u32 = 1_048_576;
const MAX_DECAL_VERTICES: usize = 262_144;
const MAX_OFFSET: f32 = 0.01;

/// An oriented box that projects a decal onto a receiver.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DecalProjector {
    /// A finite, right-handed affine map from the box −1..=1 on every axis
    /// into world space. Local +X and −Y become increasing U and V.
    /// Projection looks down local −Z.
    pub transform: Mat4,
    /// World-space offset along the facing triangle normal, in 0..=0.01.
    pub normal_offset: f32,
}

impl DecalProjector {
    /// A projector with a 1 mm normal offset in metre-based scenes.
    pub fn new(transform: Mat4) -> Self {
        Self {
            transform,
            normal_offset: 0.001,
        }
    }
}

/// Identity of the scene-owned mesh, material and node created for a decal.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MeshDecalHandle(Scoped<NodeHandle>);

/// Whether a decal's scene inputs still match its stored projection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum MeshDecalStatus {
    /// The scene can draw the decal when the target has depth.
    Ready,
    /// The receiver is hidden, has been removed, or its inputs changed.
    ReceiverChanged,
    /// The caller removed the projected texture.
    TextureRemoved,
}

/// A decal projection or removal was refused.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum MeshDecalError {
    /// The projector is singular, non-affine, non-finite, left-handed, or its offset exceeds the range.
    InvalidProjector,
    /// The receiver is missing or is not a static opaque depth-writing mesh with known placement.
    UnsupportedReceiver,
    /// The receiver geometry is non-finite or no longer available on the CPU.
    ReceiverGeometryUnavailable,
    /// The optional texture is stale or belongs to a different scene.
    InvalidTexture,
    /// The decal tint is non-finite or its alpha is outside 0..=1.
    InvalidTint,
    /// The source or clipped geometry exceeds the projection size limits.
    ProjectionTooLarge,
    /// The decal was already removed or belongs to a different scene.
    StaleDecal,
    /// The ordinary scene resource could not be installed.
    Resource(SceneError),
}

impl std::fmt::Display for MeshDecalError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::InvalidProjector => "invalid decal projector volume or normal offset",
            Self::UnsupportedReceiver => {
                "decal receiver must be a static opaque depth-writing mesh"
            }
            Self::ReceiverGeometryUnavailable => {
                "the decal receiver's CPU geometry is invalid or unavailable"
            }
            Self::InvalidTexture => "the decal texture is stale or belongs to a different scene",
            Self::InvalidTint => "invalid decal tint or alpha",
            Self::ProjectionTooLarge => "the decal projection exceeds the bounded geometry size",
            Self::StaleDecal => "the decal is stale or belongs to a different scene",
            Self::Resource(error) => return error.fmt(f),
        })
    }
}

impl std::error::Error for MeshDecalError {}

#[derive(Clone, Copy)]
struct Receiver {
    node: NodeHandle,
    mesh: MeshHandle,
    material: MaterialHandle,
    transform: Mat4,
    mesh_revision: u64,
    vertex_revision: u64,
    material_revision: u64,
}

pub(crate) struct DecalRecord {
    node: NodeHandle,
    mesh: MeshHandle,
    material: MaterialHandle,
    receiver: Receiver,
    texture: Option<TextureHandle>,
}

impl DecalRecord {
    fn status(&self, scene: &Scene) -> MeshDecalStatus {
        if !self.receiver.current(scene) {
            MeshDecalStatus::ReceiverChanged
        } else if self
            .texture
            .is_some_and(|handle| scene.texture_info(handle).is_none())
        {
            MeshDecalStatus::TextureRemoved
        } else {
            MeshDecalStatus::Ready
        }
    }
}

/// What the ordinary renderer should do with a scene-owned decal node.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DecalDraw {
    Ordinary,
    Sorted {
        receiver_mesh: MeshHandle,
        receiver_material: MaterialHandle,
        texture: Option<TextureHandle>,
    },
    Hidden,
}

impl Scene {
    /// Clips the front side of a static, opaque, non-instanced receiver to
    /// the projector volume and installs a sorted alpha decal. The decal
    /// uses the supplied texture and tint, tests depth, and writes neither
    /// depth nor shadows. It is hidden when there is no depth attachment.
    ///
    /// The receiver's world transform, mesh and material are captured when
    /// projecting. Hide, removal, replacement or mutation of those inputs
    /// suppress the decal until they match again or it is reprojected. Alpha
    /// cutouts, LOD, dynamic geometry and custom vertex shaders are refused.
    /// Returns no handle when no facing triangle overlaps the box.
    pub fn project_mesh_decal(
        &mut self,
        receiver: Scoped<NodeHandle>,
        projector: DecalProjector,
        tint: Color,
        texture: Option<Scoped<TextureHandle>>,
    ) -> Result<Option<MeshDecalHandle>, MeshDecalError> {
        let determinant = projector.transform.determinant();
        if !is_affine(projector.transform)
            || !determinant.is_finite()
            || determinant <= 0.0
            || !(0.0..=MAX_OFFSET).contains(&projector.normal_offset)
        {
            return Err(MeshDecalError::InvalidProjector);
        }
        let projector_from_world = projector.transform.inverse();
        if !projector_from_world.is_finite() {
            return Err(MeshDecalError::InvalidProjector);
        }
        if !tint.to_array().iter().all(|c| c.is_finite()) || !(0.0..=1.0).contains(&tint.a) {
            return Err(MeshDecalError::InvalidTint);
        }
        let texture = texture
            .map(|scope| {
                self.resolve(scope)
                    .ok()
                    .filter(|&handle| self.texture_info(handle).is_some())
                    .ok_or(MeshDecalError::InvalidTexture)
            })
            .transpose()?;
        let handle = self
            .resolve(receiver)
            .map_err(|_| MeshDecalError::UnsupportedReceiver)?;
        let node = self
            .node(handle)
            .ok_or(MeshDecalError::UnsupportedReceiver)?;
        let mesh = self
            .meshes
            .get(node.mesh.index(), node.mesh.generation())
            .ok_or(MeshDecalError::UnsupportedReceiver)?;
        let material = self
            .materials
            .get(node.material.index(), node.material.generation())
            .ok_or(MeshDecalError::UnsupportedReceiver)?;
        if !node.visible
            || node.instances.is_some()
            || node.lod.is_some()
            || !is_affine(node.transform)
            || mesh.info.usage != MeshUsage::Static
            || !supported_receiver(&material.material)
        {
            return Err(MeshDecalError::UnsupportedReceiver);
        }
        let receiver = Receiver {
            node: handle,
            mesh: node.mesh,
            material: node.material,
            transform: node.transform,
            mesh_revision: mesh.revision,
            vertex_revision: mesh.vertex_revision,
            material_revision: material.revision,
        };
        let source = mesh
            .data
            .as_deref()
            .ok_or(MeshDecalError::ReceiverGeometryUnavailable)?;
        let vertices = project_triangles(
            source,
            receiver.transform,
            projector_from_world,
            projector.normal_offset,
            material.material.render_state,
        )?;
        if vertices.is_empty() {
            return Ok(None);
        }
        let data = MeshData::from_standard_vertices(vertices, None)
            .map_err(|error| MeshDecalError::Resource(error.into()))?;
        let mut material =
            Material::unlit(tint).with_render_state(RenderState::blended(BlendMode::AlphaBlend));
        if let Some(texture) = texture {
            material = material.with_texture(0, texture);
        }
        let material = self
            .add_material(material)
            .map_err(MeshDecalError::Resource)?;
        let mesh = match self.add_mesh(data) {
            Ok(mesh) => mesh,
            Err(error) => {
                let _ = self.remove_material(material);
                return Err(MeshDecalError::Resource(error));
            }
        };
        let node = self.add_node(super::Node::new(mesh, material).with_cast_shadows(false));
        let record = DecalRecord {
            node,
            mesh,
            material,
            receiver,
            texture,
        };
        match self
            .decals
            .binary_search_by_key(&node.index(), |entry| entry.node.index())
        {
            Ok(index) => self.decals[index] = record,
            Err(index) => self.decals.insert(index, record),
        }
        Ok(Some(MeshDecalHandle(self.scoped(node))))
    }

    /// Releases the decal's generated node, mesh and material. The source
    /// receiver and the optional caller-owned texture remain available.
    pub fn remove_mesh_decal(&mut self, handle: MeshDecalHandle) -> Result<(), MeshDecalError> {
        let node = self
            .resolve(handle.0)
            .map_err(|_| MeshDecalError::StaleDecal)?;
        let index = self
            .decal_index(node.index())
            .filter(|&i| self.decals[i].node == node)
            .ok_or(MeshDecalError::StaleDecal)?;
        let decal = self.decals.remove(index);
        self.remove_node(decal.node)
            .map_err(MeshDecalError::Resource)?;
        self.remove_mesh(decal.mesh)
            .map_err(MeshDecalError::Resource)?;
        self.remove_material(decal.material)
            .map_err(MeshDecalError::Resource)
    }

    /// CPU geometry of the installed decal, while its vertex data is retained.
    pub fn mesh_decal_geometry(&self, handle: MeshDecalHandle) -> Option<&MeshData> {
        self.mesh(self.installed_decal(handle)?.mesh)
    }

    /// Reports why an installed decal is eligible or hidden in the scene.
    /// A target without depth or unavailable GPU resources can still suppress a ready decal.
    pub fn mesh_decal_status(&self, handle: MeshDecalHandle) -> Option<MeshDecalStatus> {
        Some(self.installed_decal(handle)?.status(self))
    }

    fn installed_decal(&self, handle: MeshDecalHandle) -> Option<&DecalRecord> {
        let node = self.resolve(handle.0).ok()?;
        let decal = &self.decals[self.decal_index(node.index())?];
        (decal.node == node).then_some(decal)
    }

    fn decal_index(&self, slot: u32) -> Option<usize> {
        self.decals
            .binary_search_by_key(&slot, |entry| entry.node.index())
            .ok()
    }

    pub(crate) fn decal_pipeline_materials(&self) -> impl Iterator<Item = (MaterialHandle, bool)> {
        self.decals.iter().map(|record| {
            let visible = self
                .node(record.node)
                .is_some_and(|node| node.visible && node.material == record.material);
            (
                record.material,
                visible && record.status(self) == MeshDecalStatus::Ready,
            )
        })
    }

    pub(crate) fn decal_draw(&self, slot: u32, has_depth: bool) -> DecalDraw {
        let Some(index) = self.decal_index(slot) else {
            return DecalDraw::Ordinary;
        };
        let decal = &self.decals[index];
        if self.nodes.live_generation(slot) != Some(decal.node.generation()) {
            return DecalDraw::Ordinary;
        }
        if has_depth && decal.status(self) == MeshDecalStatus::Ready {
            DecalDraw::Sorted {
                receiver_mesh: decal.receiver.mesh,
                receiver_material: decal.receiver.material,
                texture: decal.texture,
            }
        } else {
            DecalDraw::Hidden
        }
    }
}

impl Receiver {
    fn current(self, scene: &Scene) -> bool {
        scene.node(self.node).is_some_and(|node| {
            node.visible
                && node.mesh == self.mesh
                && node.material == self.material
                && node.transform == self.transform
                && node.instances.is_none()
                && node.lod.is_none()
        }) && scene
            .meshes
            .get(self.mesh.index(), self.mesh.generation())
            .is_some_and(|entry| {
                entry.revision == self.mesh_revision
                    && entry.vertex_revision == self.vertex_revision
            })
            && scene
                .materials
                .get(self.material.index(), self.material.generation())
                .is_some_and(|entry| entry.revision == self.material_revision)
    }
}

fn is_affine(matrix: Mat4) -> bool {
    matrix.is_finite()
        && Vec4::new(
            matrix.x_axis.w,
            matrix.y_axis.w,
            matrix.z_axis.w,
            matrix.w_axis.w,
        ) == Vec4::W
}

fn supported_receiver(material: &Material) -> bool {
    let state = material.render_state;
    let cutoff = material
        .pbr_params()
        .map(|params| params.alpha_cutoff)
        .or_else(|| material.standard_params().map(|params| params.alpha_cutoff));
    material.shader.is_builtin()
        && material.raw_bind_group.is_none()
        && material.buffers.is_empty()
        && state.depth_test
        && state.effective_depth_write()
        && state.color_write
        && state.cull != CullMode::Front
        && matches!(
            state.depth_compare,
            DepthCompare::Less | DepthCompare::LessEqual
        )
        && cutoff.is_some_and(|cutoff| cutoff <= 0.0)
}

#[derive(Clone, Copy)]
struct Projected {
    world: Vec3,
    clip: Vec3,
}

impl Projected {
    fn intersection(inside: Self, outside: Self, axis: usize, boundary: f32) -> Self {
        // Always interpolate in the same direction on a shared edge,
        // regardless of the receiver triangles' traversal order.
        let origin = f64::from(inside.clip[axis]);
        let t = ((f64::from(boundary) - origin) / (f64::from(outside.clip[axis]) - origin)) as f32;
        let mut clip = inside.clip * (1.0 - t) + outside.clip * t;
        clip[axis] = boundary;
        Self {
            world: inside.world * (1.0 - t) + outside.world * t,
            clip,
        }
    }

    fn vertex(self, normal: Vec3, offset: f32) -> StandardVertex {
        StandardVertex::new(
            (self.world + offset * normal).to_array(),
            normal.to_array(),
            [0.5 + self.clip.x * 0.5, 0.5 - self.clip.y * 0.5],
            [1.0; 4],
        )
    }
}

fn clip_plane(input: &[Projected], output: &mut Vec<Projected>, axis: usize, boundary: f32) {
    output.clear();
    let Some(&last) = input.last() else { return };
    let inside = |point: Projected| (point.clip[axis] - boundary) * boundary <= 0.0;
    let mut prev = last;
    for &next in input {
        match (inside(prev), inside(next)) {
            (true, true) => output.push(next),
            (true, false) if prev.clip[axis] != boundary => {
                output.push(Projected::intersection(prev, next, axis, boundary));
            }
            (false, true) => {
                if next.clip[axis] != boundary {
                    output.push(Projected::intersection(next, prev, axis, boundary));
                }
                output.push(next);
            }
            (true, false) | (false, false) => {}
        }
        prev = next;
    }
}

fn project_triangles(
    mesh: &MeshData,
    world_from_receiver: Mat4,
    projector_from_world: Mat4,
    offset: f32,
    state: RenderState,
) -> Result<Vec<StandardVertex>, MeshDecalError> {
    if !mesh.topology.is_triangles() {
        return Err(MeshDecalError::UnsupportedReceiver);
    }
    if mesh.vertex_count > MAX_SOURCE_VERTICES || mesh.triangle_count() > MAX_SOURCE_TRIANGLES {
        return Err(MeshDecalError::ProjectionTooLarge);
    }
    let positions: Vec<_> = mesh
        .positions()
        .map(|position| {
            let world = world_from_receiver.transform_point3(position);
            Projected {
                world,
                clip: projector_from_world.transform_point3(world),
            }
        })
        .collect();
    if positions.len() != mesh.vertex_count as usize
        || positions
            .iter()
            .any(|p| !p.world.is_finite() || !p.clip.is_finite())
    {
        return Err(MeshDecalError::ReceiverGeometryUnavailable);
    }
    let area = |[a, b, c]: [Projected; 3]| (b.clip - a.clip).cross(c.clip - a.clip).z;
    let facing = |tri| {
        let signed = area(tri);
        signed.is_finite() && signed > 1e-8
    };
    let mut output = Vec::new();
    // Each of the six planes adds at most one vertex to a convex polygon.
    let mut polygon = Vec::with_capacity(9);
    let mut scratch = Vec::with_capacity(9);
    for [a, b, c] in mesh.triangles() {
        let (Some(&a), Some(&b), Some(&c)) = (
            positions.get(a as usize),
            positions.get(b as usize),
            positions.get(c as usize),
        ) else {
            return Err(MeshDecalError::ReceiverGeometryUnavailable);
        };
        let mut tri = if state.front_face == FrontFace::Ccw {
            [a, b, c]
        } else {
            [a, c, b]
        };
        if state.cull == CullMode::None && area(tri) < 0.0 {
            tri.swap(1, 2);
        }
        if !facing(tri) {
            continue;
        }
        let [a, b, c] = tri;
        let Some(normal) = (b.world - a.world).cross(c.world - a.world).try_normalize() else {
            continue;
        };
        polygon.clear();
        polygon.extend(tri);
        for axis in 0..3 {
            for boundary in [-1.0, 1.0] {
                clip_plane(&polygon, &mut scratch, axis, boundary);
                std::mem::swap(&mut polygon, &mut scratch);
            }
        }
        let Some((&first, rest)) = polygon.split_first() else {
            continue;
        };
        for edge in rest.windows(2) {
            let tri = [first, edge[0], edge[1]];
            if !facing(tri) {
                continue;
            }
            if output.len() + 3 > MAX_DECAL_VERTICES {
                return Err(MeshDecalError::ProjectionTooLarge);
            }
            let vertices = tri.map(|p| p.vertex(normal, offset));
            if vertices
                .iter()
                .any(|vertex| !vertex.position.iter().all(|p| p.is_finite()))
            {
                return Err(MeshDecalError::ReceiverGeometryUnavailable);
            }
            output.extend(vertices);
        }
    }
    Ok(output)
}
