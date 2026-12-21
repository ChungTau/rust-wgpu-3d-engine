use std::sync::Arc;
use std::time::Duration;

use engine_core::glam::Mat4;

use crate::streaming::manifest::Error;
use crate::{
    Engine, FrameOutcome, Lod, LodLevel, MeshHandle, Node, NodeHandle, RenderError,
    ResourceRetention, Scene,
};

use super::{CityGroup, CityPlan, Snapshot, mesh_bytes};

struct InstalledGroup {
    node: NodeHandle,
    fine: MeshHandle,
    proxy: MeshHandle,
    sources: Vec<NodeHandle>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    Staged,
    Submitted,
    Active,
    Restored,
}

/// A staged installation of an offline plan into an ordinary scene.
///
/// Drive rendering through the installation while it owns the replacements.
/// Restore the source nodes before discarding the token or editing their instance lists. Source visibility edits are preserved.
#[must_use]
pub struct CityInstall {
    scene: u64,
    device: u64,
    nodes: Option<u64>,
    resources: u64,
    groups: Vec<InstalledGroup>,
    phase: Phase,
}

impl CityPlan {
    /// Validate and stage CPU-backed meshes with the original source draws still visible.
    ///
    /// The matched scene must retain CPU copies and contain the same source node
    /// population as the offline input. A failed validation leaves the scene alone.
    pub fn stage(&self, engine: &mut Engine) -> Result<CityInstall, Error> {
        let device = engine.gpu().generation();
        let max_buffer = engine.gpu().limits().max_buffer_size;
        let scene = engine.scene_mut();
        if scene.retention() != ResourceRetention::KeepCpuCopies {
            return Err(Error::Invalid("city requires CPU mesh copies"));
        }
        let snapshot = Snapshot::new(scene, self.options)?;
        if snapshot.fingerprint != self.fingerprint {
            return Err(Error::Invalid("city source revision or scene mismatch"));
        }
        let candidates = snapshot.groups(self.options);
        let mut next = candidates.iter();
        let mut pending = Vec::with_capacity(self.groups.len());
        for group in &self.groups {
            let retained = [&group.fine, &group.proxy]
                .into_iter()
                .all(|mesh| mesh_bytes(mesh) <= max_buffer && Scene::validate_mesh(mesh).is_ok());
            if !retained {
                return Err(Error::Limit("city GPU mesh size or layout"));
            }
            let first = group
                .sources
                .first()
                .ok_or(Error::Invalid("city group has no sources"))?
                .node as usize;
            let candidate = next
                .find(|candidate| candidate.ids[0] >= first)
                .filter(|candidate| candidate.ids[0] == first)
                .ok_or(Error::Invalid("city group no longer matches source"))?;
            if candidate.origin != group.origin || candidate.ids.len() != group.sources.len() {
                return Err(Error::Invalid("city group placement mismatch"));
            }
            let mut sources = Vec::with_capacity(group.sources.len());
            let mut bounds = engine_core::Aabb::EMPTY;
            for (&id, placement) in candidate.ids.iter().zip(&group.sources) {
                let source = snapshot
                    .sources
                    .get(id)
                    .ok_or(Error::Invalid("city source ordinal"))?;
                if id != placement.node as usize || source.mesh_id != placement.mesh {
                    return Err(Error::Invalid("city source remap mismatch"));
                }
                sources.push(source.handle);
                let source_bounds = source.bounds.ok_or(Error::Invalid("city source bounds"))?;
                bounds = bounds.union(&source_bounds);
            }
            let template = snapshot
                .sources
                .get(first)
                .ok_or(Error::Invalid("city template source ordinal"))?;
            let mesh = template.mesh.ok_or(Error::Invalid("city template mesh"))?;
            if bounds != group.bounds || mesh.layout != group.fine.layout {
                return Err(Error::Invalid("city source bounds or layout mismatch"));
            }
            pending.push((group, template.node.clone(), sources));
        }
        let mut install = CityInstall {
            scene: scene.id(),
            device,
            nodes: None,
            resources: 0,
            groups: Vec::with_capacity(pending.len()),
            phase: if pending.is_empty() {
                Phase::Restored
            } else {
                Phase::Staged
            },
        };
        for (group, template, sources) in pending {
            match add_group(scene, group, template, sources) {
                Ok(group) => install.groups.push(group),
                Err(error) => {
                    install.restore(scene);
                    return Err(error);
                }
            }
        }
        install.stamp(scene);
        Ok(install)
    }
}

fn add_group(
    scene: &mut Scene,
    group: &CityGroup,
    template: Node,
    sources: Vec<NodeHandle>,
) -> Result<InstalledGroup, Error> {
    let fine = scene
        .add_shared_mesh(Arc::clone(&group.fine))
        .map_err(|_| Error::Invalid("city fine mesh"))?;
    let (proxy, lod) = if Arc::ptr_eq(&group.fine, &group.proxy) {
        (fine, None)
    } else {
        let proxy = match scene.add_shared_mesh(Arc::clone(&group.proxy)) {
            Ok(proxy) => proxy,
            Err(_) => {
                let _ = scene.remove_mesh(fine);
                return Err(Error::Invalid("city proxy mesh"));
            }
        };
        let Some(lod) = Lod::new(vec![LodLevel::new(proxy, group.distance)]) else {
            let _ = scene.remove_mesh(proxy);
            let _ = scene.remove_mesh(fine);
            return Err(Error::Invalid("city proxy LOD distance"));
        };
        (proxy, Some(lod))
    };
    let node = scene.add_node(Node {
        mesh: fine,
        transform: Mat4::from_translation(group.origin),
        visible: false,
        lod,
        ..template
    });
    Ok(InstalledGroup {
        node,
        fine,
        proxy,
        sources,
    })
}

impl CityInstall {
    /// Whether the replacements are currently visible.
    pub fn is_active(&self) -> bool {
        self.phase == Phase::Active
    }

    /// Render through the ordinary frame path, using the source set while
    /// uploads are pending or after edits, eviction, or a device change.
    pub fn render_frame(
        &mut self,
        engine: &mut Engine,
        now: Duration,
    ) -> Result<FrameOutcome, RenderError> {
        if self.phase != Phase::Restored {
            if !self.valid(engine) {
                self.restore(engine.scene_mut());
            } else if self.phase == Phase::Submitted {
                match engine.context().wait_idle_timeout(Duration::ZERO) {
                    Ok(true) => self.activate(engine.scene_mut()),
                    Ok(false) => {}
                    Err(error) => {
                        self.restore(engine.scene_mut());
                        return Err(error);
                    }
                }
            }
        }

        let result = engine.render_frame(now);
        match &result {
            Ok(FrameOutcome::Rendered(stats)) if stats.nodes_skipped == 0 => {
                if self.phase == Phase::Staged {
                    self.phase = Phase::Submitted;
                }
            }
            Ok(FrameOutcome::Rendered(_)) | Err(_) => self.restore(engine.scene_mut()),
            Ok(FrameOutcome::Skipped(_)) => {}
        }
        result
    }

    /// Restore the live original nodes and remove only this installation's nodes
    /// and meshes. Calls for a different scene or a retired token do nothing.
    pub fn restore(&mut self, scene: &mut Scene) {
        if scene.id() != self.scene || self.phase == Phase::Restored {
            return;
        }
        for group in self.groups.drain(..) {
            let _ = scene.remove_node(group.node);
            if self.phase == Phase::Active {
                for source in group.sources {
                    if scene
                        .node(source)
                        .is_some_and(|node| node.instances.as_ref().is_some_and(Vec::is_empty))
                    {
                        let _ = scene.set_node_instances(source, None);
                    }
                }
            }
            if group.proxy != group.fine {
                let _ = scene.remove_mesh(group.proxy);
            }
            let _ = scene.remove_mesh(group.fine);
        }
        self.phase = Phase::Restored;
    }

    fn stamp(&mut self, scene: &Scene) {
        self.nodes = scene.instance_data_revision();
        self.resources = scene.resource_revision;
    }

    fn valid(&self, engine: &Engine) -> bool {
        let scene = engine.scene();
        scene.id() == self.scene
            && self.device == engine.gpu().generation()
            && self.resources != u64::MAX
            && self.resources == scene.resource_revision
            && self.nodes.is_some()
            && self.nodes == scene.instance_data_revision()
            && scene.retention() == ResourceRetention::KeepCpuCopies
    }

    fn activate(&mut self, scene: &mut Scene) {
        for group in &self.groups {
            for &source in &group.sources {
                let _ = scene.set_node_instances(source, Some(Vec::new()));
            }
            let _ = scene.set_node_visible(group.node, true);
        }
        self.stamp(scene);
        self.phase = Phase::Active;
    }
}
