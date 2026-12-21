//! Private realization of opted-in baked scene bindings.

mod resources;
mod shader;

use std::collections::BTreeMap;

use crate::baked::{BakedFallback, BakedLightingStatus, BakedReceiver};
use crate::scene::baked::{BakedMode, SceneBaked, compatible_material, compatible_node, has_uv1};
use crate::{MaterialHandle, NodeHandle, Scene, UploadQueue};

use super::Renderer;
use super::budget::Collector;

pub(super) use resources::{Gpu, layout_with};
pub(super) use shader::{Pipeline, source};

#[derive(Default)]
pub(super) struct State {
    scene: u64,
    asset_stamp: u64,
    stamp: Option<(u64, u64)>,
    full_atlas: bool,
    requests: BTreeMap<MaterialHandle, Result<BakedMode, BakedFallback>>,
    gpu: Option<Gpu>,
    unavailable: Option<BakedFallback>,
}

impl State {
    pub(super) fn binding(
        &self,
        material: MaterialHandle,
    ) -> Option<(BakedMode, &wgpu::BindGroup)> {
        let mode = self.requests.get(&material)?.as_ref().ok()?;
        let gpu = self.gpu.as_ref()?;
        self.unavailable.is_none().then_some((*mode, &gpu.group))
    }

    fn status(&self, material: MaterialHandle) -> Option<BakedLightingStatus> {
        let status = match *self.requests.get(&material)? {
            Err(reason) => BakedLightingStatus::Fallback(reason),
            Ok(mode) => match self.unavailable {
                Some(reason) => BakedLightingStatus::Fallback(reason),
                None => match mode {
                    BakedMode::Atlas => BakedLightingStatus::Atlas,
                    BakedMode::Grid => BakedLightingStatus::Grid,
                },
            },
        };
        Some(status)
    }

    pub(super) fn resources(&self) -> Option<&Gpu> {
        self.gpu.as_ref().filter(|_| self.unavailable.is_none())
    }

    pub(super) fn inventory(&self, collector: &mut Collector) {
        if let Some(gpu) = &self.gpu {
            gpu.inventory(collector);
        }
    }

    pub(super) fn gpu_bytes(&self) -> u64 {
        self.gpu.as_ref().map_or(0, Gpu::gpu_bytes)
    }
}

impl Renderer {
    /// Most recently evaluated baked-lighting status for a requested material.
    /// The material handle is local to the most recently synchronized scene.
    pub fn baked_lighting_status(&self, material: MaterialHandle) -> Option<BakedLightingStatus> {
        self.baked.as_deref()?.status(material)
    }

    /// Logical texture and uniform GPU bytes currently held by baked lighting.
    pub fn baked_lighting_gpu_bytes(&self) -> u64 {
        self.baked.as_deref().map_or(0, State::gpu_bytes)
    }

    pub(super) fn sync_baked(
        &mut self,
        device: &wgpu::Device,
        scene: &Scene,
        uploads: &mut UploadQueue,
    ) -> bool {
        let glass_probes = self.settings.depth_format.is_some()
            && !self.settings.order_independent_transparency
            && scene.wants_glass_probes();
        let Some(request) = scene
            .baked
            .as_deref()
            .filter(|s| !s.receivers.is_empty() || glass_probes)
        else {
            return self.baked.take().is_some();
        };
        let visibility = self.visibility_mode();
        let state = self.baked.get_or_insert_with(Default::default);
        let old_binding = active_epoch(state);
        let replaced = state.scene != scene.id() || state.asset_stamp != request.asset_stamp;
        if replaced {
            **state = State {
                scene: scene.id(),
                asset_stamp: request.asset_stamp,
                ..State::default()
            };
        }
        let stamp = scene
            .instance_data_revision()
            .map(|nodes| (scene.resource_revision, nodes));
        let changed = if stamp.is_none() || state.stamp != stamp {
            let requests = verify(scene, request);
            let changed = state.requests != requests;
            state.requests = requests;
            state.stamp = stamp;
            changed
        } else {
            false
        };
        let full_atlas = state
            .requests
            .values()
            .any(|mode| *mode == Ok(BakedMode::Atlas));
        if full_atlas != state.full_atlas {
            state.gpu = None;
            state.unavailable = None;
            state.full_atlas = full_atlas;
        }
        let asset = request
            .asset
            .as_ref()
            .filter(|_| glass_probes || state.requests.values().any(Result::is_ok));
        match asset {
            Some(_) if visibility != crate::visibility::VisibilityMode::Disabled => {
                state.gpu = None;
                state.unavailable = Some(BakedFallback::UnsupportedDraw);
            }
            Some(asset) => {
                let last = state.unavailable;
                state.unavailable = if let Some(gpu) = &mut state.gpu {
                    gpu.update(asset, request.time, uploads).err()
                } else if matches!(
                    last,
                    Some(
                        BakedFallback::DeviceLimits
                            | BakedFallback::DeviceSetup
                            | BakedFallback::AssetLimit
                    )
                ) {
                    last
                } else {
                    let cache = if let Some(cache) = self.pipelines.baked.as_deref() {
                        Ok(cache)
                    } else {
                        Pipeline::new(device)
                            .map(|pipeline| &**self.pipelines.baked.insert(Box::new(pipeline)))
                    };
                    match cache {
                        Ok(pipeline) => {
                            self.next_epoch += 1;
                            match Gpu::new(
                                asset,
                                request.time,
                                device,
                                uploads,
                                &pipeline.layout,
                                self.next_epoch,
                                full_atlas,
                            ) {
                                Ok(gpu) => {
                                    state.gpu = Some(gpu);
                                    None
                                }
                                Err(fallback) => Some(fallback),
                            }
                        }
                        Err(error) => {
                            log::debug!("baked PBR pipeline interface rejected: {error}");
                            Some(BakedFallback::DeviceSetup)
                        }
                    }
                };
            }
            None => {
                state.gpu = None;
                state.unavailable = None;
            }
        }
        changed || replaced || active_epoch(state) != old_binding
    }

    pub(super) fn fall_back_baked_pipelines(&mut self) -> bool {
        let Some(state) = self
            .baked
            .as_deref_mut()
            .filter(|state| state.gpu.is_some())
        else {
            return false;
        };
        state.gpu = None;
        state.unavailable = Some(BakedFallback::DeviceSetup);
        for material in self.mirrors.materials.iter_mut().flatten() {
            if let Some(gpu) = &mut material.gpu {
                gpu.use_public_pbr();
            }
        }
        true
    }

    pub(super) fn clear_baked_gpu(&mut self) {
        if self.baked.take().is_none() {
            return;
        }
        for mirror in &mut self.mirrors.materials {
            if mirror
                .as_ref()
                .and_then(|entry| entry.gpu.as_ref())
                .is_some_and(|gpu| matches!(gpu.group2_key, crate::pipeline::Group2Key::Baked(_)))
            {
                *mirror = None;
            }
        }
        self.synced_revision = 0;
    }
}

fn active_epoch(state: &State) -> Option<u64> {
    if state.unavailable.is_none() {
        state.gpu.as_ref().map(|gpu| gpu.epoch)
    } else {
        None
    }
}

fn verify(
    scene: &Scene,
    baked: &SceneBaked,
) -> BTreeMap<MaterialHandle, Result<BakedMode, BakedFallback>> {
    let mut uses = BTreeMap::<MaterialHandle, (usize, Option<NodeHandle>)>::new();
    for (index, generation, node) in scene.nodes.iter() {
        if baked.receivers.contains_key(&node.material) {
            let entry = uses.entry(node.material).or_default();
            entry.0 += 1;
            entry.1 = Some(NodeHandle::from_raw_parts(index, generation));
        }
    }
    baked
        .receivers
        .iter()
        .map(|(&material, record)| {
            let eligibility = (|| {
                let asset = baked.asset.as_ref().ok_or(BakedFallback::Disabled)?;
                if baked.asset_stamp != record.asset_stamp {
                    return Err(BakedFallback::StaleBinding);
                }
                let entry = scene
                    .materials
                    .get(material.index(), material.generation())
                    .ok_or(BakedFallback::StaleBinding)?;
                if !compatible_material(&entry.material)
                    || scene.cooked_material(material).is_some()
                {
                    return Err(BakedFallback::MaterialBindings);
                }
                let users = uses.get(&material).copied().unwrap_or_default();
                if users.0 > 1 {
                    return Err(BakedFallback::SharedMaterial);
                }
                let node = scene
                    .node(record.owner)
                    .ok_or(BakedFallback::StaleBinding)?;
                if users.1 != Some(record.owner) {
                    return Err(BakedFallback::StaleBinding);
                }
                if !compatible_node(node) || scene.paged_mesh(node.mesh).is_some() {
                    return Err(BakedFallback::UnsupportedDraw);
                }
                if record.receiver.mode() == BakedMode::Atlas {
                    if !has_uv1(scene, node.mesh) {
                        return Err(BakedFallback::MissingUv1);
                    }
                    if node.transform != record.atlas_transform {
                        return Err(BakedFallback::StaleBinding);
                    }
                }
                if node.mesh != record.mesh
                    || entry.binding_revision != record.material_stamp
                    || scene.baked_mesh_stamp(node.mesh) != Some(record.mesh_stamp)
                    || scene.baked_mesh_stamp(record.source) != Some(record.source_stamp)
                {
                    return Err(BakedFallback::StaleBinding);
                }
                if record.receiver == BakedReceiver::Grid
                    && asset
                        .data()
                        .sh_grid
                        .as_ref()
                        .is_some_and(|g| g.cells.len() > resources::MAX_CELLS)
                {
                    return Err(BakedFallback::AssetLimit);
                }
                Ok(record.receiver.mode())
            })();
            (material, eligibility)
        })
        .collect()
}
