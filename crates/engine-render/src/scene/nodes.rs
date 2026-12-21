//! Nodes: [`Node`] and [`InstanceTransform`], and the [`Scene`] methods
//! that add, edit and remove them.

use engine_core::Color;
use engine_core::glam::Mat4;

use super::{ImmediateData, Lod, Scene};
use crate::error::SceneError;
use crate::handle::{MaterialHandle, MeshHandle, NodeHandle};

/// One instance of an instanced node.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InstanceTransform {
    /// Instance placement, applied before the node transform
    /// (`world = node.transform × instance.transform`).
    pub transform: Mat4,
    /// Per-instance tint, multiplied with the node tint.
    pub tint: Color,
}

impl InstanceTransform {
    /// An untinted instance.
    #[inline]
    pub fn new(transform: Mat4) -> Self {
        Self {
            transform,
            tint: Color::WHITE,
        }
    }

    /// Sets the tint.
    #[inline]
    #[must_use]
    pub fn with_tint(mut self, tint: Color) -> Self {
        self.tint = tint;
        self
    }
}

/// A drawable: a mesh drawn with a material at a placement.
#[derive(Clone, Debug, PartialEq)]
pub struct Node {
    /// The geometry.
    pub mesh: MeshHandle,
    /// How it is shaded.
    pub material: MaterialHandle,
    /// World-from-object matrix.
    pub transform: Mat4,
    /// Linear RGBA tint (multiplied with the material colour by the
    /// built-in shaders).
    pub tint: Color,
    /// Hidden nodes are skipped.
    pub visible: bool,
    /// With `Some`, the mesh is drawn once per instance (one instanced
    /// draw call); `Some(vec![])` draws nothing.
    pub instances: Option<Vec<InstanceTransform>>,
    /// Bytes for the shader's immediate data block (`var<immediate>`),
    /// set before this node is drawn. `None` fills the block with zeros.
    pub immediates: Option<ImmediateData>,
    /// Whether the renderer may skip the node when its bounds (the mesh's
    /// bounds under [`Node::transform`]) are outside the camera's view
    /// ([`RenderSettings::frustum_culling`](crate::RenderSettings::frustum_culling)).
    /// Only nodes drawn with a built-in shader are culled: the engine cannot
    /// know where a custom shader puts its vertices. Instanced nodes and
    /// nodes with a [`MeshUsage::Dynamic`](crate::MeshUsage::Dynamic) mesh
    /// are never culled either. On by default; turn it off to always draw
    /// the node.
    pub cull: bool,
    /// Whether the node casts shadows when shadows are on
    /// ([`RenderSettings::shadow_map_size`](crate::RenderSettings::shadow_map_size)).
    /// Only nodes drawn with a built-in shader and an opaque (not blended)
    /// material cast; alpha-tested materials cast as if solid. On by
    /// default.
    pub cast_shadows: bool,
    /// Coarser meshes for larger distances from the camera, and the distance
    /// from which the node is hidden (see [`Lod`]); `None`, the default,
    /// always draws [`Node::mesh`].
    pub lod: Option<Lod>,
}

impl Node {
    /// A visible, untinted node at the origin.
    pub fn new(mesh: MeshHandle, material: MaterialHandle) -> Self {
        Self {
            mesh,
            material,
            transform: Mat4::IDENTITY,
            tint: Color::WHITE,
            visible: true,
            instances: None,
            immediates: None,
            cull: true,
            cast_shadows: true,
            lod: None,
        }
    }

    /// Sets the levels of detail ([`Node::lod`]).
    #[must_use]
    pub fn with_lod(mut self, lod: Lod) -> Self {
        self.lod = Some(lod);
        self
    }

    /// Sets [`Node::cast_shadows`].
    #[must_use]
    pub fn with_cast_shadows(mut self, cast_shadows: bool) -> Self {
        self.cast_shadows = cast_shadows;
        self
    }

    /// Sets the immediate data.
    #[must_use]
    pub fn with_immediates(mut self, immediates: ImmediateData) -> Self {
        self.immediates = Some(immediates);
        self
    }

    /// Sets the transform.
    #[must_use]
    pub fn with_transform(mut self, transform: Mat4) -> Self {
        self.transform = transform;
        self
    }

    /// Sets the tint.
    #[must_use]
    pub fn with_tint(mut self, tint: Color) -> Self {
        self.tint = tint;
        self
    }

    /// Sets the visibility.
    #[must_use]
    pub fn with_visible(mut self, visible: bool) -> Self {
        self.visible = visible;
        self
    }

    /// Sets whether the node may be culled ([`Node::cull`]).
    #[must_use]
    pub fn with_cull(mut self, cull: bool) -> Self {
        self.cull = cull;
        self
    }

    /// Makes the node instanced.
    #[must_use]
    pub fn with_instances(mut self, instances: Vec<InstanceTransform>) -> Self {
        self.instances = Some(instances);
        self
    }

    /// Number of instances drawn (1 for non-instanced nodes).
    pub fn instance_count(&self) -> usize {
        self.instances.as_ref().map_or(1, Vec::len)
    }
}

impl Scene {
    pub(super) fn bump_nodes(&mut self) {
        self.bump();
        self.node_revision = self.node_revision.saturating_add(1);
    }

    /// The node stream's stamp, or no stamp once it can no longer advance.
    pub(crate) fn instance_data_revision(&self) -> Option<u64> {
        (self.node_revision < u64::MAX).then_some(self.node_revision)
    }

    /// Adds a node. Its mesh and material are resolved at render time;
    /// nodes with stale references are skipped.
    pub fn add_node(&mut self, node: Node) -> NodeHandle {
        self.bump_nodes();
        let (index, generation) = self.nodes.insert(node);
        self.advance_placement_population(None);
        NodeHandle::from_raw_parts(index, generation)
    }

    /// The node.
    pub fn node(&self, handle: NodeHandle) -> Option<&Node> {
        self.nodes.get(handle.index(), handle.generation())
    }

    /// Mutable access to a node. Always marks the scene changed (bumps the
    /// revision), whether or not the caller changes anything; prefer
    /// [`Scene::set_node`] and the `set_node_*` setters in code that runs
    /// every tick. Mutable access invalidates the node's placement keys.
    pub fn node_mut(&mut self, handle: NodeHandle) -> Option<&mut Node> {
        self.nodes.get(handle.index(), handle.generation())?;
        self.bump_nodes();
        self.forget_cooked_node(handle);
        self.advance_placement_population(Some(handle));
        self.nodes.get_mut(handle.index(), handle.generation())
    }

    /// Sets the field of a node that `field` selects to `value`, bumping
    /// the revision only if it differs.
    fn set_node_field<T: PartialEq>(
        &mut self,
        handle: NodeHandle,
        value: T,
        field: impl FnOnce(&mut Node) -> &mut T,
    ) -> Result<bool, SceneError> {
        let node = self
            .nodes
            .get_mut(handle.index(), handle.generation())
            .ok_or(SceneError::StaleHandle)?;
        let slot = field(node);
        if *slot == value {
            return Ok(false);
        }
        *slot = value;
        self.forget_cooked_node(handle);
        self.bump_nodes();
        Ok(true)
    }

    /// Replaces a node wholesale. Returns whether it changed.
    pub fn set_node(&mut self, handle: NodeHandle, node: Node) -> Result<bool, SceneError> {
        let changed = self.set_node_field(handle, node, |n| n)?;
        if changed {
            self.advance_placement_population(Some(handle));
        }
        Ok(changed)
    }

    /// Sets a node's transform. Returns whether it changed.
    pub fn set_node_transform(
        &mut self,
        handle: NodeHandle,
        transform: Mat4,
    ) -> Result<bool, SceneError> {
        self.set_node_field(handle, transform, |n| &mut n.transform)
    }

    /// Sets a node's tint. Returns whether it changed.
    pub fn set_node_tint(&mut self, handle: NodeHandle, tint: Color) -> Result<bool, SceneError> {
        self.set_node_field(handle, tint, |n| &mut n.tint)
    }

    /// Sets or clears a node's immediate data. Returns whether it changed.
    pub fn set_node_immediates(
        &mut self,
        handle: NodeHandle,
        immediates: Option<ImmediateData>,
    ) -> Result<bool, SceneError> {
        self.set_node_field(handle, immediates, |n| &mut n.immediates)
    }

    /// Shows or hides a node. Returns whether it changed.
    pub fn set_node_visible(
        &mut self,
        handle: NodeHandle,
        visible: bool,
    ) -> Result<bool, SceneError> {
        self.set_node_field(handle, visible, |n| &mut n.visible)
    }

    /// Sets shadow casting and only invalidates the node when the value changes.
    pub fn set_node_casts_shadows(
        &mut self,
        handle: NodeHandle,
        casts: bool,
    ) -> Result<bool, SceneError> {
        self.set_node_field(handle, casts, |node| &mut node.cast_shadows)
    }

    /// Sets a node's mesh (resolved at render time). Returns whether it
    /// changed.
    pub fn set_node_mesh(
        &mut self,
        handle: NodeHandle,
        mesh: MeshHandle,
    ) -> Result<bool, SceneError> {
        self.set_node_field(handle, mesh, |n| &mut n.mesh)
    }

    /// Sets a node's material (resolved at render time). Returns whether it
    /// changed.
    pub fn set_node_material(
        &mut self,
        handle: NodeHandle,
        material: MaterialHandle,
    ) -> Result<bool, SceneError> {
        self.set_node_field(handle, material, |n| &mut n.material)
    }

    /// Sets a node's instances (`None` = not instanced). Returns whether
    /// they changed. An effective change clears the node's explicit keys.
    /// Use [`Scene::set_node_keyed_instances`] to track members across reordering.
    pub fn set_node_instances(
        &mut self,
        handle: NodeHandle,
        instances: Option<Vec<InstanceTransform>>,
    ) -> Result<bool, SceneError> {
        let changed = self.set_node_field(handle, instances, |n| &mut n.instances)?;
        if changed {
            self.advance_placement_population(Some(handle));
        }
        Ok(changed)
    }

    /// Removes a node.
    pub fn remove_node(&mut self, handle: NodeHandle) -> Result<(), SceneError> {
        self.nodes
            .remove(handle.index(), handle.generation())
            .ok_or(SceneError::StaleHandle)?;
        self.forget_cooked_node(handle);
        self.advance_placement_population(Some(handle));
        self.bump_nodes();
        Ok(())
    }

    /// Iterates over all nodes.
    pub fn nodes(&self) -> impl Iterator<Item = (NodeHandle, &Node)> + '_ {
        self.nodes
            .iter()
            .map(|(i, g, n)| (NodeHandle::from_raw_parts(i, g), n))
    }

    /// Number of live nodes.
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn node_stream_revision_saturates_and_never_reuses_a_stamp() {
        let mut scene = Scene::new();
        let node = scene.add_node(Node::new(
            MeshHandle::from_raw_parts(0, 1),
            MaterialHandle::from_raw_parts(0, 1),
        ));
        scene.node_revision = u64::MAX - 1;
        assert!(!scene.set_node_visible(node, true).unwrap());
        assert_eq!(scene.instance_data_revision(), Some(u64::MAX - 1));
        scene
            .set_node_immediates(node, Some(ImmediateData::new([0; 4]).unwrap()))
            .unwrap();
        assert_eq!(scene.instance_data_revision(), None);
        scene.node_mut(node).unwrap().tint = Color::RED;
        scene.remove_node(node).unwrap();
        assert_eq!(scene.instance_data_revision(), None);
    }
}
