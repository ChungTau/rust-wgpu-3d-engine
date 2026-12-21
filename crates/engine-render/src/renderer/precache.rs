//! Bounded in-memory preparation of scene material pipelines.

mod cache;
pub(crate) mod metrics;

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use engine_core::{IndexFormat, PrimitiveTopology, VertexLayout};

use crate::handle::MaterialHandle;
use crate::material::BlendMode;
use crate::pipeline::{CookedShaderKey, Group2Key, MaterialLayout, MeshLayoutKey, PipelineKey};
use crate::{RenderError, RenderState, Scene, ShaderHandle, TargetKey, UploadQueue};

use super::Renderer;
use super::mirrors::MaterialGpu;
pub(super) use cache::WarmCache;
pub use metrics::PipelineCreationCounts;

const MAX_ENTRIES: usize = 512;
const MAX_JOBS: usize = 64;
const MAX_LOOKAHEAD: usize = 8;
const SOURCE_BYTES: usize = 4 << 20;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
/// Priority in the warmup queue. Required entries precede speculative ones.
pub enum PipelinePriority {
    /// Already encountered at a capture checkpoint.
    #[default]
    Required,
    /// Predicted from bounded LOD lookahead or a speculative capture point.
    Likely,
}

/// Bounds for collecting a representative route.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PipelineCapture {
    /// Maximum portable descriptors, clamped to 512.
    pub max_descriptors: usize,
    /// Next coarser mesh layouts to inspect for each visible draw, clamped to 8.
    pub lod_lookahead: usize,
}

impl Default for PipelineCapture {
    fn default() -> Self {
        Self {
            max_descriptors: 128,
            lod_lookahead: 1,
        }
    }
}

/// Bounds for an individual preparation call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PipelineWarmup {
    /// Maximum jobs, clamped to 64. Use zero to only check matching and admission.
    pub jobs: usize,
    /// Retained prepared entries before first normal use, clamped to 512 and
    /// further limited by the renderer's material-pipeline budget.
    pub cached: usize,
}

impl Default for PipelineWarmup {
    fn default() -> Self {
        Self {
            jobs: 16,
            cached: 128,
        }
    }
}

/// Persistent within the process, portable across equivalent scenes and
/// devices. Represents shader source and exact pipeline recipes, with no
/// scene handles, device objects or driver cache blobs.
#[derive(Clone, Debug, Default)]
pub struct PipelineManifest {
    records: Vec<PipelineDescriptor>,
    omitted: usize,
    unsupported: usize,
}

impl PipelineManifest {
    /// Entries in required-first, first-observed order.
    pub fn descriptors(&self) -> &[PipelineDescriptor] {
        &self.records
    }
    /// Candidate entries lost to capture limits, including the source byte cap.
    pub fn omitted_candidates(&self) -> usize {
        self.omitted
    }
    /// Candidates unsupported by portable capture, such as application group 2.
    pub fn unsupported_candidates(&self) -> usize {
        self.unsupported
    }
}

/// Stable recipe for one material pipeline or its depth-prepass variant.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PipelineDescriptor {
    shader: ShaderRecipe,
    mesh: MeshLayoutKey,
    recipe: MaterialRecipe,
    target: TargetKey,
    requested_samples: u32,
    depth_only: bool,
    sorted_alpha: bool,
    priority: PipelinePriority,
}

impl PipelineDescriptor {
    /// Registered shader name.
    pub fn shader_name(&self) -> &str {
        &self.shader.name
    }
    /// Exact WGSL source corresponding to the recipe's shader.
    pub fn wgsl(&self) -> &str {
        &self.shader.wgsl
    }
    /// Exact MSL fragment source, for experimental shaders that supply one.
    pub fn msl_fragment(&self) -> Option<&str> {
        self.shader.msl.as_deref()
    }
    /// Exact interleaved mesh vertex layout.
    pub fn vertex_layout(&self) -> &VertexLayout {
        &self.mesh.layout
    }
    /// Mesh primitive topology.
    pub fn topology(&self) -> PrimitiveTopology {
        self.mesh.topology
    }
    /// Mesh index format when indexed.
    pub fn index_format(&self) -> Option<IndexFormat> {
        self.mesh.index_format
    }
    /// Fixed-function rasterization, color, blend and depth state.
    pub fn render_state(&self) -> RenderState {
        self.recipe.state
    }
    /// Effective target formats, sample count and OIT selection.
    pub fn target(&self) -> TargetKey {
        self.target
    }
    /// Whether this is a depth-only prepass pipeline.
    pub fn is_depth_prepass(&self) -> bool {
        self.depth_only
    }
    /// Whether the color pass uses sorted alpha while keeping the OIT attachments.
    pub fn is_forced_sorted_alpha(&self) -> bool {
        self.sorted_alpha
    }
    /// Work priority.
    pub fn priority(&self) -> PipelinePriority {
        self.priority
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct ShaderRecipe {
    // Identifies only the fixed built-ins. Custom shader handles never
    // become part of descriptors.
    builtin: Option<u8>,
    name: Arc<str>,
    wgsl: Arc<str>,
    msl: Option<Arc<str>>,
    immediate_bytes: u32,
}

impl ShaderRecipe {
    fn inventory(&self, collector: &mut super::budget::Collector) {
        collector.string(&self.name);
        collector.string(&self.wgsl);
        if let Some(msl) = &self.msl {
            collector.string(msl);
        }
    }

    fn read(scene: &Scene, handle: ShaderHandle) -> Option<Self> {
        let entry = scene.shaders.get(handle.index(), handle.generation())?;
        let builtin = handle.is_builtin().then_some(handle.index() as u8);
        Some(Self {
            builtin,
            name: Arc::from(entry.info.name.as_str()),
            wgsl: Arc::clone(&entry.source),
            msl: entry.msl_fragment.clone(),
            immediate_bytes: entry.info.immediate_size.unwrap_or(0),
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct MaterialRecipe {
    cooked: CookedShaderKey,
    group: GroupRecipe,
    layout: MaterialLayout,
    state: RenderState,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum MaterialPass {
    Color,
    Oit,
    SortedAlphaInOit,
    Depth,
}

impl MaterialPass {
    fn of(target: TargetKey, depth_only: bool, sorted_alpha: bool) -> Self {
        if depth_only {
            Self::Depth
        } else if sorted_alpha {
            Self::SortedAlphaInOit
        } else if target.oit {
            Self::Oit
        } else {
            Self::Color
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum GroupRecipe {
    None,
    Buffers(u8),
    Baked(crate::scene::baked::BakedMode),
    Surface(super::surface_effects::Mode),
}

impl GroupRecipe {
    fn of(group: &Group2Key) -> Option<Self> {
        match group {
            Group2Key::None => Some(Self::None),
            Group2Key::Buffers(n) => Some(Self::Buffers(*n)),
            Group2Key::Baked(mode) => Some(Self::Baked(*mode)),
            Group2Key::Surface(mode) => Some(Self::Surface(*mode)),
            Group2Key::Raw(_) => None,
        }
    }

    fn key(self) -> Group2Key {
        match self {
            Self::None => Group2Key::None,
            Self::Buffers(n) => Group2Key::Buffers(n),
            Self::Baked(mode) => Group2Key::Baked(mode),
            Self::Surface(mode) => Group2Key::Surface(mode),
        }
    }
}

impl MaterialRecipe {
    fn of(
        shader: ShaderHandle,
        cooked: CookedShaderKey,
        group: &Group2Key,
        state: RenderState,
    ) -> Option<Self> {
        Some(Self {
            cooked,
            group: GroupRecipe::of(group)?,
            layout: MaterialLayout::for_shader(shader, cooked, *group != Group2Key::None),
            state,
        })
    }
}

pub(super) struct Capture {
    manifest: PipelineManifest,
    seen: HashMap<PipelineKey, Option<usize>>,
    shaders: HashMap<ShaderHandle, ShaderRecipe>,
    bytes: usize,
    scene: Option<u64>,
    generation: u64,
    max: usize,
    pub(super) lookahead: usize,
    pub(super) priority: PipelinePriority,
    requested_samples: u32,
}

impl Capture {
    pub(super) fn scope(&mut self, scene: u64, generation: u64, requested_samples: u32) {
        if self.scene != Some(scene) {
            self.manifest = PipelineManifest::default();
            self.bytes = 0;
        }
        if self.scene != Some(scene)
            || self.generation != generation
            || self.requested_samples != requested_samples
        {
            self.seen.clear();
            self.shaders.clear();
        }
        self.scene = Some(scene);
        self.generation = generation;
        self.requested_samples = requested_samples;
    }

    pub(super) fn record(
        &mut self,
        scene: &Scene,
        key: PipelineKey,
        mesh: &MeshLayoutKey,
        priority: PipelinePriority,
    ) {
        if let Some(index) = self.seen.get(&key) {
            if let Some(index) = *index {
                let old = &mut self.manifest.records[index].priority;
                *old = (*old).min(priority);
            }
            return;
        }
        let record = self.portable(scene, &key, mesh, priority);
        let Some(recipe) = record else {
            self.mark(key, None);
            return;
        };
        let existing = self.manifest.records.iter().position(|old| {
            old.shader == recipe.shader
                && old.mesh == recipe.mesh
                && old.recipe == recipe.recipe
                && old.target == recipe.target
                && old.requested_samples == recipe.requested_samples
                && old.depth_only == recipe.depth_only
                && old.sorted_alpha == recipe.sorted_alpha
        });
        if let Some(index) = existing {
            let old = &mut self.manifest.records[index].priority;
            *old = (*old).min(priority);
            self.mark(key, Some(index));
            return;
        }
        let index = if self.manifest.records.len() < self.max {
            self.manifest.records.len()
        } else if let Some(index) = self
            .manifest
            .records
            .iter()
            .rposition(|old| old.priority > priority)
        {
            self.manifest.omitted = self.manifest.omitted.saturating_add(1);
            self.seen.retain(|_, slot| *slot != Some(index));
            // Replacement at the end keeps first-observed order within each
            // priority, even when old speculation is evicted.
            self.manifest.records.remove(index);
            for slot in self.seen.values_mut().flatten() {
                if *slot > index {
                    *slot -= 1;
                }
            }
            self.manifest.records.len()
        } else {
            self.manifest.omitted = self.manifest.omitted.saturating_add(1);
            self.mark(key, None);
            return;
        };
        self.manifest.records.push(recipe);
        self.mark(key, Some(index));
    }

    fn mark(&mut self, key: PipelineKey, index: Option<usize>) {
        if self.seen.len() < 2 * self.max {
            self.seen.insert(key, index);
        }
    }

    fn portable(
        &mut self,
        scene: &Scene,
        key: &PipelineKey,
        mesh: &MeshLayoutKey,
        priority: PipelinePriority,
    ) -> Option<PipelineDescriptor> {
        let Some(recipe) =
            MaterialRecipe::of(key.shader, key.cooked_shader, &key.group2, key.state)
        else {
            self.manifest.unsupported = self.manifest.unsupported.saturating_add(1);
            return None;
        };
        let shader = if let Some(shader) = self.shaders.get(&key.shader) {
            shader.clone()
        } else {
            let shader = ShaderRecipe::read(scene, key.shader)?;
            let bytes = shader.name.len()
                + shader.wgsl.len()
                + shader.msl.as_ref().map_or(0, |msl| msl.len());
            let total = self.bytes.saturating_add(bytes);
            if self.shaders.len() >= self.max || total > SOURCE_BYTES {
                self.manifest.omitted = self.manifest.omitted.saturating_add(1);
                return None;
            }
            self.bytes = total;
            self.shaders.insert(key.shader, shader.clone());
            shader
        };
        Some(PipelineDescriptor {
            shader,
            mesh: mesh.clone(),
            recipe,
            target: key.target,
            requested_samples: self.requested_samples,
            depth_only: key.depth_only,
            sorted_alpha: key.sorted_alpha,
            priority,
        })
    }

    pub(super) fn inventory(&self, collector: &mut super::budget::Collector) {
        collector.vec(&self.manifest.records);
        for record in &self.manifest.records {
            collector.vec(&record.mesh.layout.attributes);
            record.shader.inventory(collector);
        }
        for shader in self.shaders.values() {
            shader.inventory(collector);
        }
        collector.cpu((self.seen.capacity() * size_of::<(PipelineKey, Option<usize>)>()) as u64);
    }
}

/// Actual results of attempting one bounded preparation batch.
#[derive(Clone, Debug, Default)]
pub struct PipelineWarmupReport {
    /// Unavailable or obsolete recipes (source, scene, mesh, or target differs).
    pub stale: usize,
    /// Already installed or successfully prewarmed keys.
    pub cached: usize,
    /// Newly compiled successes, retained out of the draw index table.
    pub prepared: usize,
    /// Matching entries deferred by a job or cache bound.
    pub deferred: usize,
    /// Per-recipe errors from validation or actual compiler work.
    pub failures: Vec<(usize, RenderError)>,
    /// Whether the renderer opened an ordinary upload batch. That batch
    /// must be flushed or discarded even if it contains no writes.
    pub resource_upload_batch: bool,
    /// Actual compiler calls during this operation.
    pub creation: PipelineCreationCounts,
}

/// Warm lookups at the normal material pipeline entry point.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PipelineWarmupCounts {
    /// Successful warm pipelines taken on first normal use.
    pub hits: u64,
    /// Cold normal material pipeline keys, including failed attempts.
    pub misses: u64,
    /// Prepared entries retired without first normal use.
    pub evictions: u64,
    /// Successful entries awaiting first normal use.
    pub resident: usize,
}

impl Renderer {
    /// Begins an opt-in capture of the engine's visible forward material
    /// candidates. Render representative viewpoints before taking the
    /// manifest. A scene swap begins a new scene's capture.
    pub fn begin_pipeline_capture(&mut self, config: PipelineCapture) {
        self.pipeline_capture = Some(Box::new(Capture {
            manifest: PipelineManifest::default(),
            seen: HashMap::new(),
            shaders: HashMap::new(),
            bytes: 0,
            scene: None,
            generation: 0,
            max: config.max_descriptors.min(MAX_ENTRIES),
            lookahead: config.lod_lookahead.min(MAX_LOOKAHEAD),
            priority: PipelinePriority::Required,
            requested_samples: 0,
        }));
    }

    /// Sets how subsequent checkpoints in an active capture are prioritized.
    pub fn set_pipeline_capture_priority(&mut self, priority: PipelinePriority) {
        if let Some(capture) = &mut self.pipeline_capture {
            capture.priority = priority;
        }
    }

    /// Stops capture and returns the portable manifest.
    pub fn take_pipeline_manifest(&mut self) -> Option<PipelineManifest> {
        let mut manifest = self.pipeline_capture.take()?.manifest;
        manifest.records.sort_by_key(PipelineDescriptor::priority);
        Some(manifest)
    }

    /// Enables or disables actual device pipeline-creation counters. Each
    /// enable starts a new measurement. No device cache or draw state changes.
    pub fn set_pipeline_measurement(&mut self, enabled: bool) {
        self.pipeline_measurement = enabled.then(|| Arc::new(metrics::Counters::default()));
        self.pipelines.warm.measure(enabled);
    }

    /// Actual creation attempts since starting the current measurement.
    pub fn pipeline_creation_counts(&self) -> Option<PipelineCreationCounts> {
        self.pipeline_measurement
            .as_ref()
            .map(|counts| counts.snapshot())
    }

    /// Warm cache observations and current residence.
    pub fn pipeline_warmup_counts(&self) -> PipelineWarmupCounts {
        self.pipelines.warm.counts()
    }

    /// Prepares a bounded part of a manifest using current scene bindings.
    ///
    /// If ordinary scene resources require synchronization, pass an empty
    /// upload queue. This call stages one regular renderer upload batch,
    /// which the caller must flush or discard before encoding. Discard uses
    /// the renderer's usual rollback. A synchronized call stages nothing.
    /// First-time sync is explicitly unsupported with streaming or hard
    /// renderer GPU / ordinary upload limits. Replay any required feature,
    /// shadow or compute passes with ordinary frames before a timed route.
    pub fn prepare_pipeline_manifest(
        &mut self,
        device: &wgpu::Device,
        scene: &mut Scene,
        uploads: &mut UploadQueue,
        manifest: &PipelineManifest,
        config: PipelineWarmup,
    ) -> Result<PipelineWarmupReport, RenderError> {
        if manifest.records.is_empty() {
            return Ok(PipelineWarmupReport::default());
        }
        self.resolve_batches(scene)?;
        let counters = self.pipeline_measurement.clone().unwrap_or_default();
        let before = counters.snapshot();
        let this = Arc::clone(&counters);
        let mut report = metrics::scoped(Some(this), || {
            let upload_batch = self.sync_precache_resources(device, scene, uploads)?;
            let mut report = self.prepare_manifest(device, scene, manifest, config);
            report.resource_upload_batch = upload_batch;
            Ok::<_, RenderError>(report)
        })?;
        report.creation = counters.snapshot().since(before);
        Ok(report)
    }

    fn sync_precache_resources(
        &mut self,
        device: &wgpu::Device,
        scene: &mut Scene,
        uploads: &mut UploadQueue,
    ) -> Result<bool, RenderError> {
        let synced = self.device.as_ref() == Some(device)
            && self.core.is_some()
            && self.synced_scene == Some(scene.id())
            && self.synced_revision == scene.resource_revision
            && (!(scene.has_baked_request() || scene.has_surface_effects())
                || self.synced_recipe_scene_revision == scene.revision())
            && self.mirrors.stream_epoch == self.stream_epoch()
            && !self.mirrors.resource_sync_incomplete;
        if synced {
            return Ok(false);
        }
        let budget = self.resource_budget();
        if self.streaming.is_some()
            || budget.renderer_gpu_bytes.is_some()
            || budget.ordinary_upload_bytes_per_frame.is_some()
        {
            return Err(RenderError::ResourceUnavailable("pipeline warmup requires synchronized resources with streaming or hard GPU/upload budgets".into()));
        }
        if !uploads.is_empty() {
            return Err(RenderError::PendingUploads);
        }
        self.begin_resource_policy(scene, uploads)?;
        if self.device.as_ref() != Some(device) {
            if self.device.is_some() {
                self.invalidate_device();
            }
            self.device = Some(device.clone());
        }
        self.open_batch(uploads);
        self.ensure_core(device, uploads);
        self.sync_resources(device, scene, uploads);
        Ok(true)
    }

    fn prepare_manifest(
        &mut self,
        device: &wgpu::Device,
        scene: &Scene,
        manifest: &PipelineManifest,
        config: PipelineWarmup,
    ) -> PipelineWarmupReport {
        let mut report = PipelineWarmupReport::default();
        let Some(core) = &self.core else {
            return report;
        };
        let mut keys = Vec::new();
        let mut samples = HashMap::new();
        let caps = self.resource_budget();
        let effects = super::features::resolve(&super::features::FeatureInputs {
            settings: self.settings,
            ambient_occlusion_wanted: scene
                .ambient_occlusion()
                .is_some_and(|ao| ao.intensity > 0.0),
            bloom_wanted: false,
            hook_intermediate: false,
            occlusion_supported: self.settings.occlusion_culling
                && super::occlusion::supported(device),
            oit_in_build: super::oit::in_build(),
            oit_on_device: self.settings.order_independent_transparency
                && super::oit::in_build()
                && super::oit::on_device(device),
        });
        let limit = config.cached.min(MAX_ENTRIES).min(
            caps.material_pipelines
                .unwrap_or(usize::MAX)
                .saturating_sub(self.pipelines.entries.len()),
        );
        self.pipelines.warm.start(limit);
        let materials = self.compatible_recipes(scene, manifest);
        let requested_layouts: HashSet<_> = manifest
            .records
            .iter()
            .filter_map(|record| self.pipelines.find_mesh_layout(&record.mesh))
            .collect();
        let layouts: HashSet<_> = self
            .mirrors
            .meshes
            .iter()
            .flatten()
            .map(|m| m.mesh_layout)
            .chain(self.mirrors.paged_meshes.values().map(|m| m.layout))
            .filter(|layout| requested_layouts.contains(layout))
            .collect();
        for (index, (recipe, candidates)) in manifest.records.iter().zip(materials).enumerate() {
            if candidates.is_empty() {
                report.stale += 1;
                continue;
            }
            let Some(layout) = self
                .pipelines
                .find_mesh_layout(&recipe.mesh)
                .filter(|key| layouts.contains(key))
            else {
                report.stale += 1;
                continue;
            };
            if !self.precache_target(device, &effects, recipe, &mut samples) {
                report.stale += 1;
                continue;
            }
            for shader in candidates {
                let key = PipelineKey {
                    shader,
                    cooked_shader: recipe.recipe.cooked,
                    mesh_layout: layout,
                    state: recipe.recipe.state,
                    group2: recipe.recipe.group.key(),
                    target: recipe.target,
                    depth_only: recipe.depth_only,
                    sorted_alpha: recipe.sorted_alpha,
                };
                match self.pipelines.find(&key) {
                    Some(Some(_)) => {
                        report.cached += 1;
                        continue;
                    }
                    Some(None) => {
                        report.failures.push((
                            index,
                            RenderError::ResourceUnavailable(
                                "material pipeline already failed during rendering".into(),
                            ),
                        ));
                        continue;
                    }
                    None => {}
                }
                if self.pipelines.warm.contains_promote(&key, recipe.priority) {
                    report.cached += 1;
                    continue;
                }
                if keys.len() < config.jobs.min(MAX_JOBS)
                    && self.pipelines.warm.reserve(keys.len(), recipe.priority)
                {
                    keys.push((index, recipe.priority, key));
                } else {
                    report.deferred += 1;
                }
            }
        }
        super::pipeline_cache::prewarm(
            device,
            core,
            &self.mirrors.shaders,
            &mut self.pipelines,
            keys,
            &mut report,
        );
        report
    }

    fn precache_target(
        &self,
        device: &wgpu::Device,
        effects: &crate::EffectiveFeatures,
        recipe: &PipelineDescriptor,
        samples: &mut HashMap<wgpu::TextureFormat, u32>,
    ) -> bool {
        let target = recipe.target;
        if recipe.requested_samples != self.settings.sample_count
            || target.depth != self.settings.depth_format
            || (target.oit && !effects.order_independent_transparency.is_effective())
            || (recipe.depth_only && !effects.depth_prepass.is_effective())
            || (recipe.sorted_alpha
                && (!target.oit
                    || target.depth.is_none()
                    || recipe.depth_only
                    || recipe.shader.builtin != Some(ShaderHandle::UNLIT.index() as u8)
                    || recipe.recipe.state.blend != BlendMode::AlphaBlend))
        {
            return false;
        }
        if self.resource_budget().renderer_gpu_bytes.is_some() {
            return self.resolved_samples.is_some_and(|(key, count)| {
                key.color == target.color
                    && key.depth == target.depth
                    && key.requested == recipe.requested_samples
                    && count == target.samples
            });
        }
        *samples.entry(target.color).or_insert_with(|| {
            crate::target::probe_sample_count(
                device,
                target.color,
                target.depth,
                recipe.requested_samples,
            )
        }) == target.samples
    }

    pub(super) fn retain_warm_bindings(&mut self, scene: &Scene) {
        let warm = &mut self.pipelines.warm;
        if warm.counts().resident == 0 {
            return;
        }
        let mut wanted_layouts: HashSet<_> = warm.keys().map(|key| key.mesh_layout).collect();
        let mut wanted_materials: HashSet<_> = warm.keys().map(warm_material).collect();
        let layouts: HashSet<_> = self
            .mirrors
            .meshes
            .iter()
            .flatten()
            .map(|mesh| mesh.mesh_layout)
            .chain(self.mirrors.paged_meshes.values().map(|mesh| mesh.layout))
            .filter(|layout| wanted_layouts.remove(layout))
            .collect();
        let mut live = HashSet::new();
        for (gpu, passes) in material_passes(scene, &self.mirrors) {
            let Some(recipe) =
                MaterialRecipe::of(gpu.shader, gpu.cooked_shader(), &gpu.group2_key, gpu.state)
            else {
                continue;
            };
            for pass in passes {
                let item = Some((gpu.shader, recipe.clone(), pass));
                if wanted_materials.remove(&item) {
                    live.insert(item);
                }
            }
        }
        warm.retain(|key| layouts.contains(&key.mesh_layout) && live.contains(&warm_material(key)));
    }

    fn compatible_recipes(
        &self,
        scene: &Scene,
        manifest: &PipelineManifest,
    ) -> Vec<Vec<ShaderHandle>> {
        let mut shader_ids = HashMap::new();
        let keys: Vec<_> = manifest
            .records
            .iter()
            .enumerate()
            .map(|(index, record)| {
                let id = *shader_ids.entry(&record.shader).or_insert(index);
                let pass = MaterialPass::of(record.target, record.depth_only, record.sorted_alpha);
                (id, record.recipe.clone(), pass)
            })
            .collect();
        let mut recipes: HashMap<_, Vec<_>> =
            keys.iter().cloned().map(|key| (key, Vec::new())).collect();
        let mut shaders = HashMap::new();
        for (material, passes) in material_passes(scene, &self.mirrors) {
            // Match the exact shader text once per shader handle rather
            // than hashing its source again for every PBR/Standard material.
            let Some(shader) = *shaders.entry(material.shader).or_insert_with(|| {
                ShaderRecipe::read(scene, material.shader)
                    .and_then(|recipe| shader_ids.get(&recipe).copied())
            }) else {
                continue;
            };
            let Some(recipe) = MaterialRecipe::of(
                material.shader,
                material.cooked_shader(),
                &material.group2_key,
                material.state,
            ) else {
                continue;
            };
            for pass in passes {
                let Some(candidates) = recipes.get_mut(&(shader, recipe.clone(), pass)) else {
                    continue;
                };
                if candidates.len() < MAX_ENTRIES && !candidates.contains(&material.shader) {
                    candidates.push(material.shader);
                }
            }
        }
        keys.iter()
            .map(|key| recipes.get(key).cloned().unwrap_or_default())
            .collect()
    }
}

fn material_passes<'a>(
    scene: &Scene,
    mirrors: &'a super::Mirrors,
) -> impl Iterator<Item = (&'a MaterialGpu, impl Iterator<Item = MaterialPass>)> {
    let decals: HashMap<_, _> = scene.decal_pipeline_materials().collect();
    mirrors
        .materials
        .iter()
        .enumerate()
        .filter_map(move |(slot, entry)| {
            let entry = entry.as_ref()?;
            let gpu = entry.gpu.as_ref()?;
            let handle = MaterialHandle::from_raw_parts(slot as u32, entry.generation);
            let oit = match decals.get(&handle) {
                Some(false) => return None,
                Some(true) => MaterialPass::SortedAlphaInOit,
                None => MaterialPass::Oit,
            };
            let depth = gpu.prepass.then_some(MaterialPass::Depth);
            let passes = [Some(MaterialPass::Color), Some(oit), depth];
            Some((gpu, passes.into_iter().flatten()))
        })
}

fn warm_material(key: &PipelineKey) -> Option<(ShaderHandle, MaterialRecipe, MaterialPass)> {
    Some((
        key.shader,
        MaterialRecipe::of(key.shader, key.cooked_shader, &key.group2, key.state)?,
        MaterialPass::of(key.target, key.depth_only, key.sorted_alpha),
    ))
}
