//! Scene-side requests and verified bindings for static baked lighting.

use std::collections::BTreeMap;
use std::sync::Arc;

use engine_core::PrimitiveTopology;
use engine_core::glam::Mat4;

use crate::baked::{BakedAsset, BakedError, MeshSource, TimeBlend, TimeOfDay, UV1_LOCATION};
use crate::{
    BlendMode, Material, MaterialHandle, MeshHandle, Node, NodeHandle, Scoped, ShaderHandle,
};

use super::Scene;

/// Selects the diffuse source for an opt-in PBR receiver. Both modes can
/// receive the asset's box-projected reflections.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BakedReceiver {
    /// Use the irradiance atlas for an exact static placement.
    Atlas {
        /// Stable sidecar placement ID.
        placement: u64,
        /// Stable source identity and revision for the node's original mesh.
        source: MeshSource,
    },
    /// Evaluate the sidecar's SH grid at the receiver's world position.
    /// Missing samples and uncovered positions use the ordinary environment.
    Grid,
}

impl BakedReceiver {
    pub(crate) const fn mode(self) -> BakedMode {
        match self {
            Self::Atlas { .. } => BakedMode::Atlas,
            Self::Grid => BakedMode::Grid,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum BakedMode {
    Atlas,
    Grid,
}

/// Ordinary scene resources to manage after installing a receiver.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BakedInstallation {
    /// The node's mesh after installation. Atlas mode creates a UV1 copy.
    pub mesh: MeshHandle,
    /// The dedicated PBR material, initially cloned from the node's material.
    pub material: MaterialHandle,
}

/// Why a receiver request is currently using the ordinary material shader.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum BakedFallback {
    /// The scene disabled baked lighting.
    Disabled,
    /// A source, asset, material or placement was replaced or removed.
    StaleBinding,
    /// More than one node uses the dedicated material.
    SharedMaterial,
    /// The mesh no longer has the verified UV1 input.
    MissingUv1,
    /// The draw uses geometry or state unsupported by the forward baked path.
    UnsupportedDraw,
    /// The material uses cooked bindings or its own group 2.
    MaterialBindings,
    /// Required shader, texture or binding limits are unavailable.
    DeviceLimits,
    /// The baked allocation exceeds an independent bounded-resource limit.
    AssetLimit,
    /// The staged data does not fit the remaining ordinary upload budget.
    UploadBudget,
    /// The private shader or GPU resource creation was rejected.
    DeviceSetup,
}

/// Most recently evaluated baked state for one requested material.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BakedLightingStatus {
    /// The exact source atlas and eligible local probes were selected.
    Atlas,
    /// SH grid and eligible local probes were selected.
    Grid,
    /// The ordinary PBR path was selected.
    Fallback(BakedFallback),
}

#[derive(Clone, Copy)]
pub(crate) struct BakedRecord {
    pub(crate) receiver: BakedReceiver,
    pub(crate) asset_stamp: u64,
    pub(crate) owner: NodeHandle,
    pub(crate) mesh: MeshHandle,
    pub(crate) mesh_stamp: [u64; 2],
    pub(crate) source: MeshHandle,
    pub(crate) source_stamp: [u64; 2],
    pub(crate) material_stamp: u64,
    pub(crate) atlas_transform: Mat4,
}

pub(crate) struct SceneBaked {
    pub(crate) asset: Option<Arc<BakedAsset>>,
    pub(crate) asset_stamp: u64,
    pub(crate) time: TimeBlend,
    pub(crate) receivers: BTreeMap<MaterialHandle, BakedRecord>,
    retain: BTreeMap<MeshHandle, usize>,
}

impl Default for SceneBaked {
    fn default() -> Self {
        Self {
            asset: None,
            asset_stamp: 0,
            time: TimeBlend::at(TimeOfDay::Day),
            receivers: BTreeMap::new(),
            retain: BTreeMap::new(),
        }
    }
}

impl Scene {
    /// Sets the active sidecar for this scene. Replacing it invalidates
    /// previous receiver associations. Pass None to use ordinary PBR
    /// lighting. The default scene has no active sidecar.
    pub fn set_baked_lighting_asset(&mut self, asset: Option<Arc<BakedAsset>>) -> bool {
        let previous = self.baked_lighting_asset();
        if match (previous, &asset) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            _ => false,
        } {
            return false;
        }
        let stamp = self.bump_resource();
        let baked = self.baked.get_or_insert_with(Default::default);
        baked.asset = asset;
        baked.asset_stamp = stamp;
        true
    }

    /// The scene's optional baked-lighting source.
    pub fn baked_lighting_asset(&self) -> Option<&Arc<BakedAsset>> {
        self.baked.as_deref()?.asset.as_ref()
    }

    /// The currently requested baked-lighting transition.
    pub fn baked_lighting_time(&self) -> TimeBlend {
        self.baked
            .as_deref()
            .map_or(TimeBlend::at(TimeOfDay::Day), |state| state.time)
    }

    /// Sets the active time endpoints and blend factor. Returns whether
    /// the scene changed. The initial state is day.
    pub fn set_baked_lighting_time(&mut self, time: TimeBlend) -> bool {
        let baked = self.baked.get_or_insert_with(Default::default);
        if baked.time == time {
            return false;
        }
        baked.time = time;
        self.bump();
        true
    }

    /// Gives an existing node a dedicated PBR material. Atlas mode also
    /// installs a verified UV1 copy of its current source mesh. Grid mode
    /// keeps the geometry and works while the node moves.
    ///
    /// Use a plain opaque PBR node without instances, LODs, cooked bindings
    /// or immediate data. Keep the returned material exclusive to this node.
    /// The new resources are ordinary scene handles and can be removed when
    /// the application no longer needs them. Geometry, material binding or
    /// atlas transform edits invalidate the bake for the affected receiver.
    pub fn install_baked_receiver(
        &mut self,
        node: Scoped<NodeHandle>,
        receiver: BakedReceiver,
    ) -> Result<BakedInstallation, BakedError> {
        let owner = self.resolve(node).map_err(|_| BakedError::StaleSource)?;
        let current = self.node(owner).ok_or(BakedError::StaleSource)?;
        let material = self
            .material(current.material)
            .ok_or(BakedError::StaleSource)?;
        if !compatible_material(material)
            || self.cooked_material(current.material).is_some()
            || !compatible_node(current)
        {
            return Err(BakedError::Invalid(
                "unsupported baked receiver node or material",
            ));
        }
        let baked = self
            .baked
            .as_deref()
            .ok_or(BakedError::Invalid("missing baked asset"))?;
        if baked.receivers.len() >= crate::baked::MAX_PLACEMENTS {
            return Err(BakedError::Limit("baked receiver count"));
        }
        let asset = baked
            .asset
            .as_ref()
            .ok_or(BakedError::Invalid("missing baked asset"))?;
        let stamp = baked.asset_stamp;
        let source = current.mesh;
        let source_stamp = self
            .baked_mesh_stamp(source)
            .ok_or(BakedError::StaleSource)?;
        let mut node = current.clone();
        let material = material.clone();
        let mesh = match receiver {
            BakedReceiver::Atlas {
                placement,
                source: key,
            } => {
                let placed = baked.receivers.values().any(|record| {
                    record.asset_stamp == stamp && matches!(
                        record.receiver, BakedReceiver::Atlas { placement: existing, .. } if existing == placement
                    )
                });
                if placed {
                    return Err(BakedError::Invalid("atlas placement already installed"));
                }
                let copy = asset.scene_mesh_with_uv1(
                    placement,
                    key,
                    self,
                    self.scoped(source),
                    node.transform,
                )?;
                self.add_mesh(copy)
                    .map_err(|_| BakedError::Invalid("UV1 mesh installation"))?
            }
            BakedReceiver::Grid => source,
        };
        let material = self
            .add_material(material)
            .map_err(|_| BakedError::Invalid("PBR material installation"))?;
        let mesh_stamp = self.baked_mesh_stamp(mesh).ok_or(BakedError::StaleSource)?;
        let material_stamp = self
            .materials
            .get(material.index(), material.generation())
            .ok_or(BakedError::StaleSource)?
            .binding_revision;
        let atlas_transform = node.transform;
        node.mesh = mesh;
        node.material = material;
        self.set_node(owner, node)
            .map_err(|_| BakedError::StaleSource)?;

        let baked = self.baked.get_or_insert_with(Default::default);
        *baked.retain.entry(mesh).or_default() += 1;
        if mesh != source {
            *baked.retain.entry(source).or_default() += 1;
        }
        baked.receivers.insert(
            material,
            BakedRecord {
                receiver,
                asset_stamp: stamp,
                owner,
                mesh,
                mesh_stamp,
                source,
                source_stamp,
                material_stamp,
                atlas_transform,
            },
        );
        Ok(BakedInstallation { mesh, material })
    }

    /// Removes the request for a material while keeping its ordinary scene
    /// resources. The material uses ordinary PBR lighting after removal.
    pub fn remove_baked_receiver(&mut self, material: MaterialHandle) -> bool {
        let Some(baked) = &mut self.baked else {
            return false;
        };
        let Some(record) = baked.receivers.remove(&material) else {
            return false;
        };
        baked.release_mesh(record.mesh);
        if record.mesh != record.source {
            baked.release_mesh(record.source);
        }
        self.bump_resource();
        true
    }

    pub(crate) fn baked_mesh_stamp(&self, mesh: MeshHandle) -> Option<[u64; 2]> {
        let mesh = self.meshes.get(mesh.index(), mesh.generation())?;
        (mesh.info.topology == PrimitiveTopology::TriangleList)
            .then_some([mesh.revision, mesh.vertex_revision])
    }

    pub(crate) fn has_baked_request(&self) -> bool {
        self.baked.as_deref().is_some_and(|state| {
            state.asset.is_some()
                && state
                    .receivers
                    .values()
                    .any(|record| record.asset_stamp == state.asset_stamp)
        })
    }
}

impl SceneBaked {
    fn release_mesh(&mut self, handle: MeshHandle) {
        if let Some(refs) = self.retain.get_mut(&handle) {
            *refs -= 1;
            if *refs == 0 {
                self.retain.remove(&handle);
            }
        }
    }

    pub(crate) fn retain_mesh(&self, handle: MeshHandle) -> bool {
        self.retain.contains_key(&handle)
    }
}

pub(crate) fn compatible_node(node: &Node) -> bool {
    node.instances.is_none() && node.lod.is_none() && node.immediates.is_none()
}

pub(crate) fn compatible_material(material: &Material) -> bool {
    material.shader == ShaderHandle::PBR
        && material.render_state.blend == BlendMode::Opaque
        && material.buffers.is_empty()
        && material.raw_bind_group.is_none()
}

pub(crate) fn has_uv1(scene: &Scene, mesh: MeshHandle) -> bool {
    use engine_core::{VertexFormat, VertexSemantic};
    scene
        .meshes
        .get(mesh.index(), mesh.generation())
        .is_some_and(|entry| {
            entry
                .info
                .layout
                .find(VertexSemantic::TexCoord(1))
                .is_some_and(|attr| {
                    attr.shader_location == UV1_LOCATION && attr.format == VertexFormat::Float32x2
                })
        })
}
