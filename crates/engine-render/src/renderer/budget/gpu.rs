//! Frame admission for renderer-owned GPU allocations and their retirement.

use std::collections::HashSet;
use std::sync::{
    Arc, Mutex, MutexGuard, PoisonError,
    atomic::{AtomicU64, Ordering},
};

use super::{BudgetLimit, BudgetViolation};
use super::{Collector, Renderer, TextureOwner, TextureShape};
use crate::scene::MeshUsage;
use crate::target::{AttachmentKey, AttachmentPlan};
use crate::{EffectiveFeatures, RenderError, Scene};

#[derive(Default)]
pub(super) struct DeviceObjects {
    pub(super) buffers: HashSet<wgpu::Buffer>,
    pub(super) textures: HashSet<wgpu::Texture>,
}

impl DeviceObjects {
    fn extend(&mut self, other: &Self) {
        self.buffers.extend(other.buffers.iter().cloned());
        self.textures.extend(other.textures.iter().cloned());
    }

    fn inventory(&self, collector: &mut Collector, retirement: &mut RendererRetirement) {
        for buffer in &self.buffers {
            if !collector.buffers.contains(buffer) {
                retirement.buffers += 1;
                collector.buffer(buffer);
            }
        }
        for texture in &self.textures {
            if !collector.textures.contains(texture) {
                retirement.textures += 1;
                collector.texture(TextureOwner::Retired, texture);
            }
        }
    }

    fn total_bytes(&self) -> Option<u64> {
        Self::sum_bytes(self.buffers.iter(), self.textures.iter())
    }

    fn bytes_excluding(&self, live: &Self) -> Option<u64> {
        Self::sum_bytes(
            self.buffers.difference(&live.buffers),
            self.textures.difference(&live.textures),
        )
    }

    fn sum_bytes<'a>(
        mut buffers: impl Iterator<Item = &'a wgpu::Buffer>,
        mut textures: impl Iterator<Item = &'a wgpu::Texture>,
    ) -> Option<u64> {
        let buffers = buffers.try_fold(0u64, |sum, buffer| sum.checked_add(buffer.size()))?;
        textures.try_fold(buffers, |sum, texture| {
            sum.checked_add(TextureShape::of(texture).bytes()?)
        })
    }

    fn take_retired(&self, live: &Self) -> Self {
        Self {
            buffers: self.buffers.difference(&live.buffers).cloned().collect(),
            textures: self.textures.difference(&live.textures).cloned().collect(),
        }
    }

    fn remove_aliased(&mut self, live: &Self) {
        self.buffers.retain(|buffer| !live.buffers.contains(buffer));
        self.textures
            .retain(|texture| !live.textures.contains(texture));
    }

    fn is_empty(&self) -> bool {
        self.buffers.is_empty() && self.textures.is_empty()
    }
}

struct Retired {
    last_use: u64,
    objects: DeviceObjects,
}

/// Numbers separately attributable to ordinary allocations awaiting positive
/// completion proof. Their known bytes are already in the ordinary GPU tally.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct RendererRetirement {
    /// Retained ordinary buffers.
    pub buffers: usize,
    /// Retained ordinary textures.
    pub textures: usize,
    /// Known logical bytes. Unknown texture sizes are omitted.
    pub bytes: u64,
}

/// The renderer retains old objects until an ordered completion proves their
/// last possible use. The standalone renderer never infers completion from
/// upload flushes or a trimmed cache.
#[derive(Default)]
pub(super) struct Lifetime {
    submitted: Option<u64>,
    serial: u64,
    live: DeviceObjects,
    scratch: DeviceObjects,
    unproven: DeviceObjects,
    last_use: u64,
    retirement: Arc<RetirementQueue>,
}

#[derive(Default)]
struct RetirementQueue {
    completed: AtomicU64,
    held: Mutex<Vec<Retired>>,
}

impl RetirementQueue {
    fn lock(&self) -> MutexGuard<'_, Vec<Retired>> {
        self.held.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn complete(&self, serial: u64) {
        let mut held = self.lock();
        let completed = self
            .completed
            .fetch_max(serial, Ordering::AcqRel)
            .max(serial);
        let released: Vec<_> = held
            .extract_if(.., |entry| entry.last_use <= completed)
            .collect();
        drop(held);
        drop(released);
    }
}

impl Lifetime {
    pub(super) fn track(&mut self, current: DeviceObjects) {
        let mut retired = self.retirement.lock();
        let finished = self.retirement.completed.load(Ordering::Acquire);
        for entry in &mut *retired {
            entry.objects.remove_aliased(&current);
        }
        retired.retain(|entry| !entry.objects.is_empty());
        if self.last_use > finished {
            let mut objects = self.live.take_retired(&current);
            objects.remove_aliased(&self.unproven);
            if !objects.is_empty() {
                retired.push(Retired {
                    last_use: self.last_use,
                    objects,
                });
            }
        }
        self.scratch = std::mem::replace(&mut self.live, current);
        self.scratch.buffers.clear();
        self.scratch.textures.clear();
    }

    pub(super) fn bytes(&self) -> Option<u64> {
        let active = self.live.total_bytes()?;
        let unproven = self.unproven.bytes_excluding(&self.live)?;
        self.retirement
            .lock()
            .iter()
            .try_fold(active.checked_add(unproven)?, |sum, entry| {
                sum.checked_add(entry.objects.total_bytes()?)
            })
    }

    fn record(&mut self, current: DeviceObjects, engine_owns_submission: bool) {
        self.track(current);
        if engine_owns_submission {
            self.serial = self.serial.saturating_add(1);
            self.last_use = self.serial;
            self.submitted = Some(self.serial);
        } else {
            self.unproven.extend(&self.live);
            self.submitted = None;
        }
    }

    fn completion(&mut self) -> Option<impl FnOnce() + Send + 'static> {
        let serial = self.submitted.take()?;
        let retirement = Arc::clone(&self.retirement);
        Some(move || retirement.complete(serial))
    }

    pub(super) fn inventory(&self, collector: &mut Collector) -> RendererRetirement {
        let held = self.retirement.lock();
        let finished = self.retirement.completed.load(Ordering::Acquire);
        let before = collector.inventory.ordinary.gpu;
        let mut retirement = RendererRetirement::default();
        for entry in &*held {
            entry.objects.inventory(collector, &mut retirement);
        }
        self.unproven.inventory(collector, &mut retirement);
        // A trim can detach active objects between two rendering calls.
        if self.last_use > finished {
            self.live.inventory(collector, &mut retirement);
        }
        retirement.bytes = collector.inventory.ordinary.gpu.saturating_sub(before);
        retirement
    }
}

impl Renderer {
    fn device_objects(&mut self) -> DeviceObjects {
        let scratch = self
            .resource_policy
            .lifetime
            .as_mut()
            .map(|lifetime| std::mem::take(&mut lifetime.scratch))
            .unwrap_or_default();
        let mut collector = Collector {
            handles_only: true,
            buffers: scratch.buffers,
            textures: scratch.textures,
            ..Collector::default()
        };
        self.inventory_gpu(&mut collector);
        DeviceObjects {
            buffers: collector.buffers,
            textures: collector.textures,
        }
    }

    /// Record only when the owning host positively knows a submission took
    /// place. This returns a notification to install after the queue submit.
    pub(crate) fn resource_completion_callback(
        &mut self,
    ) -> Option<impl FnOnce() + Send + 'static> {
        self.attachments.submitted();
        self.resource_policy.lifetime.as_mut()?.completion()
    }

    pub(in crate::renderer) fn record_resource_lifetime(&mut self, engine_owns_submission: bool) {
        self.resource_policy.raw_frames_recorded |= !engine_owns_submission;
        if self.resource_policy.lifetime.is_none() {
            return;
        }
        let current = self.device_objects();
        if let Some(lifetime) = &mut self.resource_policy.lifetime {
            lifetime.record(current, engine_owns_submission);
        }
    }

    pub(crate) fn refresh_resource_lifetime(&mut self) {
        if self.resource_policy.lifetime.is_none() {
            return;
        }
        let current = self.device_objects();
        if let Some(lifetime) = &mut self.resource_policy.lifetime {
            lifetime.track(current);
        }
    }

    pub(in crate::renderer) fn reset_resource_lifetime(&mut self) {
        self.resource_policy.lifetime = None;
    }

    pub(in crate::renderer) fn reset_resource_device(&mut self) {
        self.reset_resource_lifetime();
        self.resource_policy.raw_frames_recorded = false;
    }

    pub(super) fn begin_tracking_retirement(&mut self) {
        if self.resource_policy.lifetime.is_none() {
            let live = self.device_objects();
            let mut lifetime = Lifetime {
                serial: 1,
                last_use: 1,
                live,
                ..Lifetime::default()
            };
            if self.resource_policy.raw_frames_recorded {
                lifetime.unproven.extend(&lifetime.live);
            }
            self.resource_policy.lifetime = Some(lifetime);
        }
    }

    pub(in crate::renderer) fn admit_renderer_gpu(
        &mut self,
        scene: &Scene,
        device: &wgpu::Device,
        key: AttachmentKey,
        attachment_plan: AttachmentPlan,
        features: &EffectiveFeatures,
    ) -> Result<(), RenderError> {
        let Some(cap) = self.resource_policy.settings.renderer_gpu_bytes else {
            return Ok(());
        };
        let unsupported = if features.occlusion_culling.is_effective() {
            Some("GPU allocation plan for Hi-Z occlusion")
        } else if self.forward_lighting_mode.uses_view() && scene.lights.len() != 0 {
            Some("GPU allocation plan for view-space lighting")
        } else if self.visibility_mode() != crate::visibility::VisibilityMode::Disabled {
            Some("GPU allocation plan for visibility rendering")
        } else if scene.environment().is_some() {
            Some("GPU allocation plan for environment baking")
        } else if scene.cooked.is_some() {
            Some("GPU allocation plan for cooked scene resources")
        } else if scene.has_baked_request() {
            Some("GPU allocation plan for baked lighting")
        } else if scene.has_surface_effects() {
            Some("GPU allocation plan for optional surface effects")
        } else {
            None
        };
        if let Some(operation) = unsupported {
            return Err(self.reject_resource_budget(BudgetViolation {
                limit: BudgetLimit::Unsupported,
                cap: Some(cap),
                required: None,
                operation,
            }));
        }

        let current = self.device_objects();
        let lifetime = self
            .resource_policy
            .lifetime
            .get_or_insert_with(|| Lifetime {
                // Existing objects may have been used before budgeting was installed.
                last_use: 1,
                serial: 1,
                ..Lifetime::default()
            });
        lifetime.track(current);
        let baseline = lifetime.bytes();
        let additional = self.plan_gpu_growth(scene, device, key, attachment_plan, features);
        let required = baseline.and_then(|base| base.checked_add(additional?));
        super::policy::check_limit(
            BudgetLimit::RendererGpu,
            cap,
            required,
            "frame GPU allocation with replacement overlap",
        )
        .map_err(|violation| self.reject_resource_budget(violation))
    }

    fn plan_gpu_growth(
        &self,
        scene: &Scene,
        device: &wgpu::Device,
        key: AttachmentKey,
        attachment_plan: AttachmentPlan,
        features: &EffectiveFeatures,
    ) -> Option<u64> {
        let mut bytes = self.plan_mirror_growth(scene)?;
        let current_instances = self
            .core
            .as_ref()
            .map_or(super::super::shared::INITIAL_INSTANCE_CAPACITY, |core| {
                core.instance_capacity
            });
        if self.core.is_none() {
            bytes = bytes.checked_add(super::super::shared::core_gpu_bytes())?;
        }
        let instances = scene.nodes.iter().try_fold(0u64, |sum, (_, _, node)| {
            let count = node.instances.as_ref().map_or(1, Vec::len) as u64;
            sum.checked_add(count)
        })?;
        let limits = device.limits();
        let directional = self.directional_shadow_growth(scene, key, &limits);
        let local = self.local_shadow_growth(scene, &limits);
        // The diagnostic reference layout duplicates each caster's records for
        // every layer it reaches. The normal layout shares one caster across layers.
        let reference = crate::draw_list::reference();
        let streams = 1 + directional.instance_copies(reference) + local.instance_copies(reference);
        let instance_bytes = instances
            .checked_mul(streams)?
            .checked_mul(crate::INSTANCE_STRIDE)?;
        if instance_bytes > current_instances {
            bytes = bytes.checked_add(
                super::super::shared::instance_capacity(
                    instance_bytes,
                    current_instances,
                    limits.max_buffer_size,
                )
                .ok()?,
            )?;
        }
        bytes = bytes.checked_add(attachment_plan.additional_bytes()?)?;
        if features.tone_mapping.is_effective() && self.tone_mapper.is_none() {
            bytes = bytes.checked_add(super::super::tone_map::allocation_bytes())?;
        }
        let size = (key.width, key.height);
        if features.ambient_occlusion.is_effective() {
            bytes = bytes.checked_add(super::super::ssao::Ssao::plan_gpu_growth(
                self.ssao.as_ref(),
                size,
                self.post_process_quality.ambient_occlusion,
            )?)?;
        }
        if features.bloom.is_effective() {
            bytes = bytes.checked_add(super::super::bloom::Bloomer::plan_gpu_growth(
                self.bloomer.as_ref(),
                size,
                self.post_process_quality.bloom_max_levels,
            )?)?;
        }
        bytes = bytes.checked_add(directional.allocation_bytes)?;
        bytes = bytes.checked_add(local.allocation_bytes)?;
        bytes.checked_add(self.light_grid.plan_world_growth(
            scene.lights.len(),
            features.tiled_lighting.is_effective(),
            self.forward_lighting_mode,
        ))
    }

    fn directional_shadow_growth(
        &self,
        scene: &Scene,
        target: AttachmentKey,
        limits: &wgpu::Limits,
    ) -> ShadowGrowth {
        use super::super::shadows::{self, ShadowMap};
        let requested = self.settings.shadow_map_size;
        if requested == 0 {
            return ShadowGrowth::default();
        }
        let size = shadows::map_size(requested, limits);
        let aspect = target.width as f32 / target.height as f32;
        let Some(cascades) = shadows::fit(
            scene.camera(),
            aspect,
            scene.directional().direction,
            scene.shadows(),
            size,
        ) else {
            return ShadowGrowth::default();
        };
        let layers = cascades
            .count
            .min(limits.max_texture_array_layers as usize)
            .max(1);
        let allocation_bytes = if self
            .shadow_map
            .as_ref()
            .is_some_and(|map| map.is(size, layers))
        {
            0
        } else {
            ShadowMap::allocation_bytes(size, layers)
        };
        ShadowGrowth {
            allocation_bytes,
            layers,
        }
    }

    fn local_shadow_growth(&self, scene: &Scene, limits: &wgpu::Limits) -> ShadowGrowth {
        use super::super::shadows::{self, ShadowMap};
        let requested = self.settings.local_shadow_map_size;
        if requested == 0 {
            return ShadowGrowth::default();
        }
        let device_layers = limits.max_texture_array_layers as usize;
        let upper_layers = scene
            .lights
            .iter()
            .filter(|(_, _, light)| light.shadows)
            .take(crate::MAX_LOCAL_LIGHTS)
            .count()
            .saturating_mul(6)
            .min(crate::MAX_LOCAL_SHADOW_LAYERS)
            .min(device_layers);
        let size = shadows::map_size(requested, limits);
        let allocation_bytes = (1..=upper_layers)
            .rev()
            .map(|count| {
                count
                    .next_power_of_two()
                    .min(crate::MAX_LOCAL_SHADOW_LAYERS)
                    .min(device_layers)
            })
            .find(|&layers| {
                self.local_shadow_map
                    .as_ref()
                    .is_none_or(|map| !map.is(size, layers))
            })
            .map_or(0, |layers| ShadowMap::allocation_bytes(size, layers));
        ShadowGrowth {
            allocation_bytes,
            layers: upper_layers,
        }
    }

    fn plan_mirror_growth(&self, scene: &Scene) -> Option<u64> {
        use super::super::mirrors::lookup;
        let same = self.synced_scene == Some(scene.id());
        if same
            && self.synced_revision == scene.resource_revision
            && self.mirrors.stream_epoch == self.stream_epoch()
        {
            // Installing a hard GPU cap disables the Unlit table. Unchanged
            // material revisions can still need their first legacy uniform.
            if !self.mirrors.deferred_unlit_params {
                return Some(0);
            }
            let deferred = self
                .mirrors
                .materials
                .iter()
                .flatten()
                .filter(|mirror| {
                    mirror
                        .gpu
                        .as_ref()
                        .is_some_and(|gpu| gpu.has_deferred_unlit())
                })
                .count();
            return buffer_capacity(u64::from(crate::shader::MAX_PARAMS_SIZE))?
                .checked_mul(deferred as u64);
        }
        let mut bytes = 0u64;
        for (index, generation, entry) in scene.meshes.iter() {
            if same
                && lookup(&self.mirrors.meshes, index, generation, |m| m.generation)
                    .is_some_and(|m| m.revision == entry.revision)
            {
                continue;
            }
            let Some(data) = &entry.data else { continue };
            let dynamic = entry.info.usage == MeshUsage::Dynamic;
            bytes = bytes.checked_add(mesh_buffer_capacity(
                data.vertex_data.len() as u64,
                dynamic,
            )?)?;
            if let Some(indices) = &data.indices {
                bytes = bytes.checked_add(mesh_buffer_capacity(
                    indices.as_bytes().len() as u64,
                    dynamic,
                )?)?;
            }
        }
        for (index, generation, entry) in scene.textures.iter() {
            if entry.levels.is_none()
                || (same
                    && lookup(&self.mirrors.textures, index, generation, |m| m.generation)
                        .is_some_and(|m| m.revision == entry.revision))
            {
                continue;
            }
            let info = entry.info;
            bytes = bytes.checked_add(texture_2d_bytes(
                info.width,
                info.height,
                info.mip_level_count,
                1,
                crate::texture::texture_format(info.format),
            )?)?;
        }
        for (index, generation, entry) in scene.buffers.iter() {
            if !same
                || lookup(&self.mirrors.buffers, index, generation, |m| m.generation)
                    .is_none_or(|mirror| mirror.revision != entry.revision)
            {
                bytes = bytes.checked_add(buffer_capacity(entry.size)?)?;
            }
        }
        for (index, generation, _) in scene.materials.iter() {
            if !same
                || lookup(&self.mirrors.materials, index, generation, |m| m.generation)
                    .is_none_or(|mirror| mirror.params.is_none())
            {
                bytes = bytes
                    .checked_add(buffer_capacity(u64::from(crate::shader::MAX_PARAMS_SIZE))?)?;
            }
        }
        Some(bytes)
    }
}

#[derive(Default)]
struct ShadowGrowth {
    allocation_bytes: u64,
    layers: usize,
}

impl ShadowGrowth {
    fn instance_copies(&self, reference: bool) -> u64 {
        if reference {
            self.layers as u64
        } else {
            u64::from(self.layers != 0)
        }
    }
}

pub(in crate::renderer) fn buffer_capacity(bytes: u64) -> Option<u64> {
    let alignment = wgpu::COPY_BUFFER_ALIGNMENT;
    let bytes = bytes.max(alignment);
    let remainder = bytes % alignment;
    bytes.checked_add((alignment - remainder) % alignment)
}

pub(in crate::renderer) fn mesh_buffer_capacity(bytes: u64, dynamic: bool) -> Option<u64> {
    buffer_capacity(if dynamic {
        bytes.checked_next_power_of_two()?
    } else {
        bytes
    })
}

pub(crate) fn texture_2d_bytes(
    width: u32,
    height: u32,
    mip_levels: u32,
    samples: u32,
    format: wgpu::TextureFormat,
) -> Option<u64> {
    TextureShape {
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        dimension: wgpu::TextureDimension::D2,
        mip_levels,
        samples,
        format,
    }
    .bytes()
}
