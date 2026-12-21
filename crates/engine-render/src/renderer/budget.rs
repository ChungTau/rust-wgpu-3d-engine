//! Logical memory inventory for resources owned by the engine.

mod gpu;
mod policy;
pub use gpu::RendererRetirement;
pub(crate) use gpu::texture_2d_bytes;
pub(in crate::renderer) use gpu::{buffer_capacity, mesh_buffer_capacity};
pub(super) use policy::State as PolicyState;
pub use policy::{BudgetLimit, BudgetViolation, ResourceBudget, ResourcePressure, ResourceRelief};

use std::collections::HashSet;
use std::sync::Arc;

use engine_core::{Indices, MeshData};

use super::Renderer;
use crate::handle::MeshHandle;
use crate::streaming::{Cost, SessionAccounting};
use crate::texture::TextureLevels;
use crate::{Scene, UploadQueue, UploadStats};

/// The engine subsystem that owns a texture allocation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum TextureOwner {
    /// Scene textures created by the ordinary mirror.
    Scene,
    /// Engine placeholders bound instead of missing inputs.
    Placeholder,
    /// Forward attachments, including the OIT targets.
    Attachment,
    /// Optional idle forward attachments awaiting ordered reuse.
    IdleAttachment,
    /// Engine-owned headless output or retained image target.
    Offscreen,
    /// Directional or local shadow map.
    Shadow,
    /// Environment bake or BRDF lookup resource.
    Environment,
    /// Baked lighting atlas or cube array.
    BakedLighting,
    /// Ambient occlusion.
    AmbientOcclusion,
    /// Bloom or tone mapping.
    PostProcessing,
    /// World or view-space light grid.
    Lighting,
    /// Hierarchical depth used by occlusion culling.
    Occlusion,
    /// An ordinary texture waiting for positive completion evidence.
    Retired,
}

/// Logical size of one ordinary texture allocation. Views of the same allocation
/// appear once. Streamed textures are reported by the streaming ledger.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TextureAllocation {
    /// Subsystem retaining the allocation.
    pub owner: TextureOwner,
    /// Width, height and depth or array layers of mip zero.
    pub size: wgpu::Extent3d,
    /// Texture topology, including whether depth shrinks between mips.
    pub dimension: wgpu::TextureDimension,
    /// All allocated mip levels.
    pub mip_levels: u32,
    /// Samples per texel.
    pub samples: u32,
    /// Texture format.
    pub format: wgpu::TextureFormat,
    /// Whether transient storage was requested. The backend may still allocate storage.
    pub transient: bool,
    /// Block-rounded texels × samples, excluding backend overhead and alignment.
    /// Could be unknown for an opaque format. Depth24Plus uses a four-byte estimate.
    pub bytes: Option<u64>,
}

/// Cached pipeline and layout object counts. Driver allocation sizes are unavailable.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct PipelineInventory {
    /// Live successful material and tracked feature pipelines.
    pub successful: usize,
    /// Live cached failures for the same caches.
    pub failed: usize,
    /// Completed material compilation results awaiting installation.
    /// These can already own driver pipeline objects.
    pub prepared: usize,
    /// Retained pipeline and bind group layouts in the tracked caches.
    pub layouts: usize,
}

/// Upload queue capacity, pending write volume and last flush volume.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct UploadInventory {
    /// Allocated capacity of the queue-owned byte arena and moved byte vectors.
    pub owned_capacity_bytes: u64,
    /// Pending ordinary payload bytes, including borrowed scene copies.
    pub pending_ordinary_bytes: u64,
    /// Pending streamed payload bytes, already represented by the streaming reservations.
    pub pending_streamed_bytes: u64,
    /// The last flush's actual queue writes, including streamed writes.
    pub last_flush: UploadStats,
}

/// High-water values from explicit inventory samples.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SampledMemoryPeak {
    /// Per-category high water. Categories can peak on different samples.
    pub categories: Cost,
    /// Highest simultaneous sum of the tracked ordinary CPU, staging and GPU bytes.
    /// Overflowing samples are excluded.
    pub simultaneous_bytes: u64,
    /// Number of samples taken.
    pub samples: u64,
}

impl SampledMemoryPeak {
    pub(crate) fn observe(&mut self, current: Cost, overflowed: bool) {
        self.categories.cpu = self.categories.cpu.max(current.cpu);
        self.categories.staging = self.categories.staging.max(current.staging);
        self.categories.gpu = self.categories.gpu.max(current.gpu);
        if !overflowed
            && let Some(total) = current
                .cpu
                .checked_add(current.staging)
                .and_then(|bytes| bytes.checked_add(current.gpu))
        {
            self.simultaneous_bytes = self.simultaneous_bytes.max(total);
        }
        self.samples = self.samples.saturating_add(1);
    }
}

/// Categories for which a sample does not establish allocation sizes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum InventoryGap {
    /// Backend alignment, compression state and driver PSO storage.
    Driver,
    /// External drawables, hooks, and surface-managed memory.
    External,
    /// Ordinary GPU objects kept alive by a caller, backend or command buffer
    /// after the renderer drops its direct reference.
    OrdinaryInFlight,
    /// Retained CPU allocations that are outside the measured scene payload and scratch.
    OtherCpu,
    /// Cooked mesh payloads have independent source reservations for their lifetime.
    CookedSourceLedgers,
    /// A tracked texture has an opaque or unrepresentable texel layout.
    TextureSize,
    /// Pipeline counts cover separately inventoried caches only.
    PipelineCaches,
}

/// Live material parameter storage owned by the renderer. These bytes are
/// included in [`ResourceInventory::ordinary`] and exclude retired buffers.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[non_exhaustive]
pub struct MaterialUniformInventory {
    /// Validated ordinary Unlit mirrors without a legacy uniform or bind group.
    pub deferred_unlit: usize,
    /// Live individual material uniform buffers.
    pub legacy_buffers: usize,
    /// Logical capacity of the individual buffers.
    pub legacy_buffer_bytes: u64,
    /// Logical capacity of the shared Unlit storage table, if allocated.
    pub unlit_table_bytes: u64,
}

/// One inventory sample. Values are logical charges, independent of the OS
/// process footprint and physical GPU allocations.
#[derive(Clone, Debug, Default)]
pub struct ResourceInventory {
    /// Tracked ordinary allocations; excludes the overlapping streaming scopes.
    /// CPU and staging count distinct ownership. Unknown allocations are omitted.
    pub ordinary: Cost,
    /// The measured scene and its retained source payload, a subset of ordinary CPU bytes.
    pub scene_cpu_bytes: u64,
    /// Persistent texture allocation descriptors, each counted once.
    pub textures: Vec<TextureAllocation>,
    /// Upload metrics. Pending and flushed bytes are volumes, not additional allocations.
    pub uploads: UploadInventory,
    /// Cached pipeline object counts.
    pub pipelines: PipelineInventory,
    /// The overlapping global and device streaming accounting scopes, if attached.
    pub streaming: Option<SessionAccounting>,
    /// Arithmetic overflow occurred; saturated counters are still usable as lower bounds.
    pub overflowed: bool,
    /// Ordinary resources retired by the renderer, awaiting completion.
    pub renderer_retirement: RendererRetirement,
    /// Explicit gaps in inventory coverage.
    pub gaps: Vec<InventoryGap>,
    /// High water across samples in this scope.
    pub sampled_peak: SampledMemoryPeak,
}

#[derive(Clone, Copy)]
pub(crate) struct TextureShape {
    pub(crate) size: wgpu::Extent3d,
    pub(crate) dimension: wgpu::TextureDimension,
    pub(crate) mip_levels: u32,
    pub(crate) samples: u32,
    pub(crate) format: wgpu::TextureFormat,
}

impl TextureShape {
    pub(crate) fn of(texture: &wgpu::Texture) -> Self {
        Self {
            size: texture.size(),
            dimension: texture.dimension(),
            mip_levels: texture.mip_level_count(),
            samples: texture.sample_count(),
            format: texture.format(),
        }
    }

    pub(crate) fn bytes(self) -> Option<u64> {
        let (block_width, block_height) = self.format.block_dimensions();
        let block_bytes = match self.format {
            wgpu::TextureFormat::Depth24Plus => 4,
            _ => self.format.block_copy_size(None)?,
        };
        let mut bytes = 0u64;
        for mip in 0..self.mip_levels {
            let size = self.size.mip_level_size(mip, self.dimension);
            let level = u64::from(size.width.div_ceil(block_width))
                .checked_mul(u64::from(size.height.div_ceil(block_height)))?
                .checked_mul(u64::from(size.depth_or_array_layers))?
                .checked_mul(u64::from(block_bytes))?
                .checked_mul(u64::from(self.samples))?;
            bytes = bytes.checked_add(level)?;
        }
        Some(bytes)
    }
}

#[derive(Default)]
pub(crate) struct Collector {
    handles_only: bool,
    inventory: ResourceInventory,
    textures: HashSet<wgpu::Texture>,
    buffers: HashSet<wgpu::Buffer>,
    sources: HashSet<usize>,
}

impl Collector {
    fn add(total: &mut u64, bytes: u64, overflowed: &mut bool) {
        if let Some(next) = total.checked_add(bytes) {
            *total = next;
        } else {
            *overflowed = true;
            *total = u64::MAX;
        }
    }

    pub(crate) fn cpu(&mut self, bytes: u64) {
        if self.handles_only {
            return;
        }
        Self::add(
            &mut self.inventory.ordinary.cpu,
            bytes,
            &mut self.inventory.overflowed,
        );
    }

    pub(crate) fn vec<T>(&mut self, values: &Vec<T>) {
        self.cpu((values.capacity() as u64).saturating_mul(size_of::<T>() as u64));
    }

    fn staging(&mut self, bytes: u64) {
        Self::add(
            &mut self.inventory.ordinary.staging,
            bytes,
            &mut self.inventory.overflowed,
        );
    }

    fn gpu(&mut self, bytes: u64) {
        Self::add(
            &mut self.inventory.ordinary.gpu,
            bytes,
            &mut self.inventory.overflowed,
        );
    }

    pub(crate) fn buffer(&mut self, buffer: &wgpu::Buffer) {
        if self.buffers.insert(buffer.clone()) && !self.handles_only {
            self.gpu(buffer.size());
        }
    }

    pub(crate) fn view(&mut self, owner: TextureOwner, view: &wgpu::TextureView) {
        self.texture(owner, view.texture());
    }

    pub(crate) fn texture(&mut self, owner: TextureOwner, texture: &wgpu::Texture) {
        if !self.textures.insert(texture.clone()) || self.handles_only {
            return;
        }
        let shape = TextureShape::of(texture);
        let bytes = shape.bytes();
        if let Some(bytes) = bytes {
            self.gpu(bytes);
        } else if !self.inventory.gaps.contains(&InventoryGap::TextureSize) {
            self.inventory.gaps.push(InventoryGap::TextureSize);
        }
        self.inventory.textures.push(TextureAllocation {
            owner,
            size: shape.size,
            dimension: shape.dimension,
            mip_levels: shape.mip_levels,
            samples: shape.samples,
            format: shape.format,
            transient: texture
                .usage()
                .contains(wgpu::TextureUsages::TRANSIENT_ATTACHMENT),
            bytes,
        });
    }

    pub(crate) fn pipelines(
        &mut self,
        successful: usize,
        failed: usize,
        prepared: usize,
        layouts: usize,
    ) {
        if self.handles_only {
            return;
        }
        let tally = &mut self.inventory.pipelines;
        tally.successful = tally.successful.saturating_add(successful);
        tally.failed = tally.failed.saturating_add(failed);
        tally.prepared = tally.prepared.saturating_add(prepared);
        tally.layouts = tally.layouts.saturating_add(layouts);
    }

    pub(crate) fn mesh(&mut self, mesh: &Arc<MeshData>) {
        if self.sources.insert(Arc::as_ptr(mesh) as usize) {
            self.vec(&mesh.vertex_data);
            match &mesh.indices {
                Some(Indices::U16(indices)) => self.vec(indices),
                Some(Indices::U32(indices)) => self.vec(indices),
                None => {}
            }
            self.vec(&mesh.layout.attributes);
        }
    }

    pub(crate) fn levels(&mut self, levels: &Arc<TextureLevels>) {
        if self.sources.insert(Arc::as_ptr(levels) as usize) {
            self.vec(&levels.levels);
            for level in &levels.levels {
                self.vec(&level.pixels);
            }
        }
    }

    pub(crate) fn shared_bytes(&mut self, bytes: &Arc<Vec<u8>>) {
        if self.sources.insert(Arc::as_ptr(bytes) as usize) {
            self.vec(bytes);
        }
    }

    pub(crate) fn upload_stats(&mut self, inventory: UploadInventory) {
        self.staging(inventory.owned_capacity_bytes);
        self.inventory.uploads = inventory;
    }

    pub(super) fn string(&mut self, text: &Arc<str>) {
        if self.sources.insert(text.as_ptr() as usize) {
            self.cpu(text.len() as u64);
        }
    }

    fn scene(&mut self, scene: &Scene) {
        self.cpu(scene.meshes.backing_bytes());
        self.cpu(scene.textures.backing_bytes());
        self.cpu(scene.buffers.backing_bytes());
        self.cpu(scene.materials.backing_bytes());
        self.cpu(scene.nodes.backing_bytes());
        self.cpu(scene.shaders.backing_bytes());
        self.cpu(scene.lights.backing_bytes());
        self.vec(&scene.decals);
        for (_, _, shader) in scene.shaders.iter() {
            for code in std::iter::once(&shader.source).chain(&shader.msl_fragment) {
                self.string(code);
            }
        }
        for (index, generation, entry) in scene.meshes.iter() {
            let charged = scene.cooked.as_ref().is_some_and(|ledger| {
                ledger
                    .mesh_charge(MeshHandle::from_raw_parts(index, generation))
                    .is_some()
            });
            if charged {
                if !self
                    .inventory
                    .gaps
                    .contains(&InventoryGap::CookedSourceLedgers)
                {
                    self.inventory.gaps.push(InventoryGap::CookedSourceLedgers);
                }
            } else if let Some(mesh) = &entry.data {
                self.mesh(mesh);
            }
            self.vec(&entry.patches);
            for (_, bytes) in &entry.patches {
                self.vec(bytes);
            }
        }
        for (_, _, entry) in scene.textures.iter() {
            if let Some(levels) = &entry.levels {
                self.levels(levels);
            }
        }
        for (_, _, entry) in scene.buffers.iter() {
            self.shared_bytes(&entry.data);
        }
        for (_, _, entry) in scene.materials.iter() {
            self.vec(&entry.material.params);
            self.vec(&entry.material.buffers);
        }
        for (_, _, node) in scene.nodes.iter() {
            if let Some(instances) = &node.instances {
                self.vec(instances);
            }
            if let Some(data) = &node.immediates {
                self.cpu(data.len() as u64);
            }
        }
        if let Some(baked) = &scene.baked {
            self.cpu(size_of::<crate::scene::baked::SceneBaked>() as u64);
            self.cpu(
                (baked.receivers.len()
                    * size_of::<(crate::MaterialHandle, crate::scene::baked::BakedRecord)>())
                    as u64,
            );
            if let Some(asset) = &baked.asset {
                let data = asset.data();
                for layer in &data.atlas {
                    self.vec(layer);
                }
                self.vec(&data.placements);
                for placement in &data.placements {
                    self.vec(&placement.charts);
                    self.vec(&placement.triangles);
                }
                if let Some(grid) = &data.sh_grid {
                    self.vec(&grid.cells);
                }
                self.vec(&data.probes);
                for probe in &data.probes {
                    for layer in &probe.texels {
                        self.vec(layer);
                    }
                }
            }
        }
        if let Some(effects) = &scene.surface_effects {
            self.cpu(size_of::<crate::scene::surface_effects::SurfaceRequests>() as u64);
            self.cpu(
                (effects.glass.len() * size_of::<(crate::MaterialHandle, crate::ThinGlass)>())
                    as u64,
            );
        }
        self.inventory.scene_cpu_bytes = self.inventory.ordinary.cpu;
    }
}

impl Renderer {
    /// Samples the live parameter storage of the currently mirrored scene.
    /// Pending writes describe the same buffers and do not add to these totals.
    pub fn material_uniform_inventory(&self) -> MaterialUniformInventory {
        let mut inventory = MaterialUniformInventory {
            unlit_table_bytes: self
                .core
                .as_ref()
                .map_or(0, |core| core.unlit_table.allocation_bytes()),
            ..MaterialUniformInventory::default()
        };
        for material in self.mirrors.materials.iter().flatten() {
            if let Some(params) = &material.params {
                inventory.legacy_buffers += 1;
                inventory.legacy_buffer_bytes =
                    inventory.legacy_buffer_bytes.saturating_add(params.size());
            } else if material
                .gpu
                .as_ref()
                .is_some_and(|gpu| gpu.has_deferred_unlit())
            {
                inventory.deferred_unlit += 1;
            }
        }
        inventory
    }

    /// Samples logical resource usage of this renderer, the current scene and
    /// its upload queue. Calls should use the same scene and queue for a
    /// meaningful high water. Caller-owned targets are outside this scope.
    pub fn sample_resource_inventory(
        &mut self,
        scene: &Scene,
        uploads: &UploadQueue,
    ) -> ResourceInventory {
        self.refresh_resource_lifetime();
        let mut inventory = self.inventory(scene, uploads, []);
        self.resource_peak
            .observe(inventory.ordinary, inventory.overflowed);
        inventory.sampled_peak = self.resource_peak;
        inventory
    }

    pub(crate) fn inventory<'a>(
        &self,
        scene: &Scene,
        uploads: &UploadQueue,
        offscreen: impl IntoIterator<Item = &'a wgpu::Texture>,
    ) -> ResourceInventory {
        let mut collector = Collector::default();
        collector.scene(scene);
        uploads.inventory(&mut collector);
        for batch in self.pending.iter().chain(&self.deferred) {
            batch.ticket.inventory(&mut collector);
        }
        for batch in &self.orphans {
            batch.inventory(&mut collector);
        }
        self.inventory_gpu(&mut collector);
        for texture in offscreen {
            collector.texture(TextureOwner::Offscreen, texture);
        }
        if let Some(lifetime) = &self.resource_policy.lifetime {
            collector.inventory.renderer_retirement = lifetime.inventory(&mut collector);
        }
        let inventory = &mut collector.inventory;
        inventory.streaming = self.streaming_accounting();
        inventory.gaps.extend([
            InventoryGap::Driver,
            InventoryGap::External,
            InventoryGap::OrdinaryInFlight,
            InventoryGap::OtherCpu,
            InventoryGap::PipelineCaches,
        ]);
        collector.inventory
    }

    pub(super) fn inventory_gpu(&self, collector: &mut Collector) {
        for mesh in self.mirrors.meshes.iter().flatten() {
            collector.buffer(&mesh.vertex);
            if let Some((index, _)) = &mesh.index {
                collector.buffer(index);
            }
        }
        for texture in self.mirrors.textures.iter().flatten() {
            collector.view(TextureOwner::Scene, &texture.view);
        }
        for buffer in self.mirrors.buffers.iter().flatten() {
            collector.buffer(&buffer.buffer);
        }
        for material in self.mirrors.materials.iter().flatten() {
            if let Some(params) = &material.params {
                collector.buffer(params);
            }
            if let Some(gpu) = &material.gpu {
                collector.vec(&gpu.pipelines);
            }
        }
        self.attachments.inventory(collector);
        if let Some(core) = &self.core {
            core.inventory(collector);
        }
        if !collector.handles_only {
            self.pipelines.inventory(collector);
            if let Some(capture) = &self.pipeline_capture {
                capture.inventory(collector);
            }
            self.composite.inventory(collector);
        }
        if let Some(baked) = &self.baked {
            baked.inventory(collector);
        }
        if let Some(surface) = &self.surface {
            surface.inventory(collector);
        }
        for map in self.shadow_map.iter().chain(&self.local_shadow_map) {
            map.inventory(collector);
        }
        if let Some(ibl) = &self.ibl {
            ibl.inventory(collector);
        }
        if let Some(environment) = &self.environment {
            environment.inventory(collector);
        }
        if let Some(ssao) = &self.ssao {
            ssao.inventory(collector);
        }
        if let Some(bloom) = &self.bloomer {
            bloom.inventory(collector);
        }
        if let Some(tone_mapper) = &self.tone_mapper {
            tone_mapper.inventory(collector);
        }
        self.light_grid.inventory(collector);
        if let Some(occlusion) = &self.occlusion {
            occlusion.inventory(collector);
        }
        collector.vec(&self.draws);
        collector.vec(&self.draw_batches);
        collector.vec(&self.shadow_draws);
        collector.vec(&self.local_shadow_draws);
        collector.vec(&self.local_shadow_frusta);
        collector.vec(&self.lod_levels);
        collector.vec(&self.quarantine);
        collector.vec(&self.errors);
        collector.vec(&self.deferred);
        collector.vec(&self.orphans);
        self.sort_scratch.inventory(collector);
        self.light_selection.inventory(collector);
    }
}

#[cfg(test)]
mod tests;
