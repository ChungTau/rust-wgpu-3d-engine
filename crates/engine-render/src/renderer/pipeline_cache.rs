//! The render pipeline cache: interned mesh layouts, pipeline layouts,
//! storage-buffer bind group layouts and the pipelines themselves
//! (failures included).
//!
//! A frame that needs new pipelines compiles them together, on up to
//! [`MAX_COMPILE_THREADS`] threads ([`prepare_pipelines`]), before it gives
//! them their entries in the order the sequential search would have
//! created them ([`resolve_pipeline`]): entry indices, error order and
//! statistics do not depend on the number of threads. The threads that
//! help are a pool the renderer keeps ([`WorkerPool`]).

use std::collections::{HashMap, hash_map::Entry};
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::thread;

use super::materials::cooked::CookedCache;
use super::mirrors::{ShaderMirror, lookup};
use super::shared::Core;
use super::workers::{WorkerError, WorkerPool, run_jobs};
use super::{RenderStats, Renderer};
use crate::error::{RenderError, ShaderError};
use crate::material::BlendMode;
use crate::pipeline::{
    self, CookedShaderKey, Group2Key, MaterialLayout, MeshLayoutKey, PipelineDesc, PipelineKey,
    VertexPlan,
};
use crate::scene::Scene;
use crate::scope;
use crate::shader::ShaderInfo;

/// Most threads (the calling one included) that compile one frame's new
/// pipelines. Metal's shader compiler scales to about 4 (2.7x for 4
/// sources, 3.8x for 8 on an M5 Pro); more only adds threads.
pub(super) const MAX_COMPILE_THREADS: usize = 4;

pub(super) struct PipelineEntry {
    pub(super) pipeline: Option<wgpu::RenderPipeline>,
    pub(super) needs_defaults: bool,
    /// Bytes of immediate data the pipeline's layout holds (the shader's
    /// `var<immediate>` block; 0 without one).
    pub(super) immediate_size: u32,
    /// When the main pass draws it.
    pub(super) stage: DrawStage,
}

/// When the main pass draws a pipeline's batches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DrawStage {
    /// First, in draw-list order: opaque draws.
    Opaque,
    /// Then, in any order: blended draws adding to the order-independent
    /// transparency sums, which are then composited.
    Accumulate,
    /// Last, in draw-list order (back to front): the other blended draws.
    Sorted,
}

/// The fragment entry point of a built-in shader that adds to the
/// order-independent transparency sums, for a pipeline of `key` that draws
/// into them. Built-in shaders only: they declare no `@group(2)`, so the
/// storage-binding reflection, which covers `vs_main` and `fs_main`, misses
/// nothing an application's material binds.
fn oit_entry(key: &PipelineKey) -> Option<&'static str> {
    if !key.target.oit || key.depth_only || !key.shader.is_builtin() || !key.state.color_write {
        return None;
    }
    match key.state.blend {
        BlendMode::AlphaBlend => Some("fs_oit"),
        // Where the shaders encode sRGB themselves, sorted premultiplied
        // blending adds the encoded premultiplied colour, which no average
        // of linear colours reproduces: such draws stay sorted.
        BlendMode::Premultiplied if !super::encode::needs_manual_srgb(key.target.color) => {
            Some("fs_oit_premultiplied")
        }
        _ => None,
    }
}

#[derive(Default)]
pub(super) struct Pipelines {
    map: HashMap<PipelineKey, u32>,
    pub(super) entries: Vec<PipelineEntry>,
    /// Pipeline layouts by material layout, group-2 layout and immediate data size.
    pub(super) layouts: HashMap<(MaterialLayout, Group2Key, u32), wgpu::PipelineLayout>,
    pub(super) cooked: Option<Box<CookedCache>>,
    mesh_layouts: HashMap<MeshLayoutKey, u32>,
    mesh_layout_list: Vec<MeshLayoutKey>,
    pub(super) buffer_layouts: [Option<wgpu::BindGroupLayout>; 5],
    pub(super) epoch: u64,
    /// Pipelines compiled by [`prepare_pipelines`] that have no entry yet:
    /// [`resolve_pipeline`] takes them in the order it meets their keys.
    prepared: HashMap<PipelineKey, Prepared>,
    /// Threads that compile a frame's new pipelines (0: automatic).
    compile_threads: usize,
    /// Run first on every thread started to compile pipelines.
    compile_setup: Option<fn()>,
    /// The threads that help compile material pipelines.
    pool: WorkerPool,
    /// The threads that help create feature passes
    /// (`Renderer::with_feature_passes`): a pool of their own, because the
    /// material pipelines are compiled while those are created.
    pub(super) feature_pool: WorkerPool,
}

/// A pipeline compiled (or failed) before it was given an entry.
#[derive(Default)]
struct Prepared {
    pipeline: Option<wgpu::RenderPipeline>,
    /// Reported when the entry is made.
    error: Option<RenderError>,
    // Keep a failed worker preparation in the pending map until the draw
    // sweep ends. Other draws using this key must not repeat the jobs.
    worker_failed: bool,
    needs_defaults: bool,
    immediate_size: u32,
}

impl Prepared {
    fn worker_failure(error: WorkerError) -> Self {
        Self {
            error: Some(error.into()),
            worker_failed: true,
            ..Self::default()
        }
    }
}

impl Pipelines {
    pub(super) fn intern_layout(&mut self, key: MeshLayoutKey) -> u32 {
        if let Some(&id) = self.mesh_layouts.get(&key) {
            return id;
        }
        let id = self.mesh_layout_list.len() as u32;
        self.mesh_layout_list.push(key.clone());
        self.mesh_layouts.insert(key, id);
        id
    }

    /// An interned mesh layout.
    pub(super) fn mesh_layout(&self, id: u32) -> Option<&MeshLayoutKey> {
        self.mesh_layout_list.get(id as usize)
    }

    pub(super) fn buffer_layout(
        &mut self,
        device: &wgpu::Device,
        count: u8,
    ) -> &wgpu::BindGroupLayout {
        let i = usize::from(count).min(4);
        self.buffer_layouts[i].get_or_insert_with(|| pipeline::buffers_layout(device, i as u8))
    }

    /// Drops every pipeline (layouts and interned mesh layouts stay).
    pub(super) fn clear_pipelines(&mut self) {
        self.map.clear();
        self.entries.clear();
        self.prepared.clear();
        self.epoch += 1;
    }

    /// Releases entries, including cached failures, whose shader generation
    /// has gone away. The remaining pipelines keep their relative order.
    pub(super) fn retain_live_shaders(&mut self, scene: &Scene) {
        let live = |key: &PipelineKey| scene.shader_info(key.shader).is_some();
        self.prepared.retain(|key, _| live(key));
        let mut retired = Vec::new();
        self.map.retain(|key, index| {
            if live(key) {
                true
            } else {
                retired.push(*index);
                false
            }
        });
        if retired.is_empty() {
            return;
        }

        retired.sort_unstable();
        let live_count = self.entries.len() - retired.len();
        if retired[0] as usize == live_count {
            self.entries.truncate(live_count);
        } else {
            let mut next_retired = retired.iter().copied().peekable();
            let mut index = 0;
            self.entries.retain(|_| {
                let keep = next_retired.next_if_eq(&index).is_none();
                index += 1;
                keep
            });
            for index in self.map.values_mut() {
                let preceding = retired.partition_point(|&removed| removed < *index);
                *index -= preceding as u32;
            }
        }
        // Material indices (including the numbers of freed tail entries)
        // are valid only for the previous epoch. Recorded command buffers
        // already hold the wgpu objects their draws reference.
        self.epoch += 1;
    }

    /// The entry of `key` if it has one: `Some(Some(index))` for a
    /// pipeline, `Some(None)` for a cached failure.
    pub(super) fn find(&self, key: &PipelineKey) -> Option<Option<u32>> {
        let &index = self.map.get(key)?;
        Some(
            self.entries[index as usize]
                .pipeline
                .as_ref()
                .map(|_| index),
        )
    }

    /// Drops everything made for a device (after `invalidate_device`). The
    /// compile settings and the threads stay: the threads hold nothing of
    /// a device between batches.
    pub(super) fn reset(&mut self) {
        *self = Self {
            epoch: self.epoch + 1,
            compile_threads: self.compile_threads,
            compile_setup: self.compile_setup,
            pool: std::mem::take(&mut self.pool),
            feature_pool: std::mem::take(&mut self.feature_pool),
            ..Self::default()
        };
    }

    /// Drops the prepared pipelines no entry took: speculative depth-only
    /// variants of pipelines that failed (see `Renderer::build_draws`), or
    /// what a build that panicked left.
    pub(super) fn discard_prepared(&mut self) {
        if !self.prepared.is_empty() {
            self.prepared.clear();
        }
    }

    /// Threads that compile one batch of new pipelines (also the feature
    /// passes' pipelines, see `Renderer::with_feature_passes`).
    pub(super) fn threads(&self) -> usize {
        match self.compile_threads {
            0 => thread::available_parallelism()
                .map_or(1, NonZeroUsize::get)
                .min(MAX_COMPILE_THREADS),
            n => n,
        }
    }

    /// The function run first on every thread started to compile.
    pub(super) fn compile_setup(&self) -> Option<fn()> {
        self.compile_setup
    }
}

impl Renderer {
    /// Sets how many threads compile the new material pipelines of a frame
    /// together: `0` (the default) uses up to 4 (fewer on a device with
    /// fewer cores), `1` compiles them one after the other on the calling
    /// thread. The result does not depend on it: pipelines, their order,
    /// the errors and the statistics are the same.
    ///
    /// The calling thread compiles too and waits for the others before the
    /// frame goes on (no work outlives the call). The others are threads
    /// the renderer keeps: started the first time a frame has two or more
    /// new pipelines, reused by later frames (so their number stays
    /// bounded: at most `threads - 1` for material pipelines and as many
    /// for feature passes), and stopped when the renderer is dropped. They
    /// get the system's default priority; see
    /// [`Renderer::set_compile_thread_setup`].
    #[doc(hidden)]
    pub fn set_compile_threads(&mut self, threads: usize) {
        self.pipelines.compile_threads = threads;
    }

    /// Sets a function run first on every thread started to compile
    /// pipelines (once per thread: the threads are reused), for instance to
    /// give it the calling thread's priority (`pthread_set_qos_class_self_np`
    /// on Apple platforms, which new threads do not inherit). Threads
    /// started before stop, so every thread that compiles has run it. A
    /// panic in it reaches the caller of the encode.
    #[doc(hidden)]
    pub fn set_compile_thread_setup(&mut self, setup: Option<fn()>) {
        self.pipelines.compile_setup = setup;
        self.pipelines.pool = WorkerPool::default();
        self.pipelines.feature_pool = WorkerPool::default();
    }
}

/// Finds the pipeline for `key`, or gives it an entry: the pipeline
/// [`prepare_pipelines`] compiled for it, else one compiled now on this
/// thread. Failures are cached too, so a broken pipeline is reported once
/// rather than every frame.
pub(super) fn resolve_pipeline(
    device: &wgpu::Device,
    core: &Core,
    shaders: &[Option<ShaderMirror>],
    pipelines: &mut Pipelines,
    key: PipelineKey,
    stats: &mut RenderStats,
    errors: &mut Vec<RenderError>,
) -> Option<u32> {
    if let Some(found) = pipelines.find(&key) {
        return found;
    }
    let (key, prepared) = match pipelines.prepared.entry(key) {
        Entry::Occupied(mut entry) if entry.get().worker_failed => {
            errors.extend(entry.get_mut().error.take());
            return None;
        }
        Entry::Occupied(entry) => entry.remove_entry(),
        Entry::Vacant(entry) => {
            let key = entry.into_key();
            let mut one = prepare(
                device,
                core,
                shaders,
                pipelines,
                std::slice::from_ref(&key),
                1,
            );
            (key, one.pop().unwrap_or_default())
        }
    };
    let index = pipelines.entries.len() as u32;
    let oit_entry = oit_entry(&key);
    let stage = match (oit_entry, key.state.blend) {
        (Some(_), _) => DrawStage::Accumulate,
        (None, blend) if blend.is_blended() => DrawStage::Sorted,
        (None, _) => DrawStage::Opaque,
    };
    if let Some(error) = prepared.error {
        errors.push(error);
    }
    let ok = prepared.pipeline.is_some();
    if ok {
        stats.pipelines_created += 1;
    }
    pipelines.entries.push(PipelineEntry {
        pipeline: prepared.pipeline,
        needs_defaults: prepared.needs_defaults,
        immediate_size: prepared.immediate_size,
        stage,
    });
    pipelines.map.insert(key, index);
    ok.then_some(index)
}

/// Compiles the pipelines of `keys` (none of which has an entry), together,
/// for [`resolve_pipeline`] to take.
pub(super) fn prepare_pipelines(
    device: &wgpu::Device,
    core: &Core,
    shaders: &[Option<ShaderMirror>],
    pipelines: &mut Pipelines,
    keys: Vec<PipelineKey>,
) {
    let threads = pipelines.threads();
    let prepared = prepare(device, core, shaders, pipelines, &keys, threads);
    pipelines.prepared.extend(keys.into_iter().zip(prepared));
}

/// One pipeline to compile: everything [`pipeline::create_render_pipeline`]
/// needs, made on the calling thread (and owned, for a pool thread).
struct Job {
    /// Index into the batch.
    slot: usize,
    key: PipelineKey,
    info: Arc<ShaderInfo>,
    module: wgpu::ShaderModule,
    msl_fragment: Option<wgpu::ShaderModule>,
    layout: wgpu::PipelineLayout,
    mesh: MeshLayoutKey,
    plan: VertexPlan,
}

impl Job {
    /// Creates the pipeline inside error scopes of the calling thread
    /// (wgpu's error scopes are per thread): its validation error is
    /// returned, never raised to the device.
    fn compile(&self, device: &wgpu::Device) -> (wgpu::RenderPipeline, Option<String>) {
        let key = &self.key;
        scope::capture(device, || {
            pipeline::create_render_pipeline(
                device,
                &PipelineDesc {
                    label: &self.info.name,
                    module: &self.module,
                    msl_fragment: self.msl_fragment.as_ref(),
                    info: &self.info,
                    layout: &self.layout,
                    mesh: &self.mesh,
                    plan: &self.plan,
                    state: &key.state,
                    target: &key.target,
                    depth_only: key.depth_only,
                    oit_entry: oit_entry(key),
                },
            )
        })
    }
}

/// The pipelines of `keys`, in order. What needs `pipelines` (pipeline
/// and bind group layouts) and every error before compilation is done
/// here, in order; only [`Job::compile`] runs on other threads.
fn prepare(
    device: &wgpu::Device,
    core: &Core,
    shaders: &[Option<ShaderMirror>],
    pipelines: &mut Pipelines,
    keys: &[PipelineKey],
    threads: usize,
) -> Vec<Prepared> {
    let mut out: Vec<Prepared> = Vec::with_capacity(keys.len());
    let mut jobs = Vec::new();
    for (slot, key) in keys.iter().enumerate() {
        out.push(Prepared::default());
        let shader = lookup(shaders, key.shader.index(), key.shader.generation(), |m| {
            m.generation
        });
        let mesh = pipelines
            .mesh_layout_list
            .get(key.mesh_layout as usize)
            .cloned();
        let (Some(shader), Some(module), Some(mesh)) =
            (shader, shader.and_then(|s| s.module.as_ref()), mesh)
        else {
            continue;
        };
        let material_shape = MaterialLayout::for_shader(
            key.shader,
            key.cooked_shader,
            key.group2 != Group2Key::None,
        );
        let cooked = pipelines.cooked.as_deref();
        let module = if key.cooked_shader == CookedShaderKey::Public {
            Some(module)
        } else {
            cooked.and_then(|cache| cache.module(key.cooked_shader))
        };
        let material_layout = match material_shape {
            MaterialLayout::Public => Some(&core.material_layout),
            MaterialLayout::UnlitFiltered => Some(core.unlit_material_layout(device)),
            _ => cooked.and_then(|cache| cache.layout(material_shape)),
        };
        let (Some(module), Some(material_layout)) = (module, material_layout) else {
            out[slot].error = Some(RenderError::Shader(ShaderError::Interface {
                name: shader.info.name.clone(),
                message: "missing prepared cooked material shader or layout".to_owned(),
            }));
            continue;
        };
        let module = module.clone();
        let material_layout = material_layout.clone();
        // Shaders whose block the device cannot hold have no module (see
        // `sync_shaders`), so this fits.
        let immediate_size = shader.info.immediate_size.unwrap_or(0);
        let plan = match pipeline::plan_vertex_inputs(&mesh.layout, &shader.info) {
            Ok(plan) => plan,
            Err(message) => {
                out[slot].error = Some(RenderError::Shader(ShaderError::Interface {
                    name: shader.info.name.clone(),
                    message,
                }));
                continue;
            }
        };
        let group2_layout = match &key.group2 {
            Group2Key::None => None,
            Group2Key::Buffers(n) => Some(pipelines.buffer_layout(device, *n).clone()),
            Group2Key::Raw(layout) => Some(layout.clone()),
        };
        // In a scope: a raw bind group layout of another (lost) device
        // fails here. A failed layout stays cached, as it always has: the
        // pipelines made with it fail in turn.
        let (layout, error) = scope::capture(device, || {
            pipelines
                .layouts
                .entry((material_shape, key.group2.clone(), immediate_size))
                .or_insert_with(|| {
                    device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some("engine material pipeline"),
                        bind_group_layouts: &[
                            Some(&core.frame_layout),
                            Some(&material_layout),
                            group2_layout.as_ref(),
                            Some(&core.shadow_layout),
                        ],
                        immediate_size,
                    })
                })
                .clone()
        });
        if let Some(message) = error {
            out[slot].error = Some(RenderError::Shader(ShaderError::Device {
                name: shader.info.name.clone(),
                message,
            }));
            continue;
        }
        out[slot].needs_defaults = !plan.defaults.is_empty();
        out[slot].immediate_size = immediate_size;
        jobs.push(Job {
            slot,
            key: key.clone(),
            info: shader.info.clone(),
            module,
            msl_fragment: shader.msl_fragment.clone(),
            layout,
            mesh,
            plan,
        });
    }
    let named: Vec<(usize, Arc<ShaderInfo>)> = jobs
        .iter()
        .map(|job| (job.slot, job.info.clone()))
        .collect();
    let setup = pipelines.compile_setup;
    let worker_device = device.clone();
    let ((), compiled) = run_jobs(
        &mut pipelines.pool,
        jobs,
        threads,
        setup,
        move |job: &Job| job.compile(&worker_device),
        || (),
    );
    let compiled = match compiled {
        Ok(compiled) => compiled,
        Err(error) => {
            for (slot, _) in named {
                out[slot] = Prepared::worker_failure(error);
            }
            return out;
        }
    };
    for ((slot, info), (pipeline, error)) in named.into_iter().zip(compiled) {
        let prepared = &mut out[slot];
        match error {
            None => prepared.pipeline = Some(pipeline),
            Some(message) => {
                *prepared = Prepared {
                    error: Some(RenderError::Shader(ShaderError::Device {
                        name: info.name.clone(),
                        message,
                    })),
                    ..Prepared::default()
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::TargetKey;
    use crate::{RenderSettings, ShaderHandle, UploadQueue};

    #[test]
    fn failed_worker_preparation_is_reported_once_and_never_cached() {
        let Some(context) = super::super::tests::context() else {
            return;
        };
        let device = context.device();
        let mut renderer = Renderer::new(device, RenderSettings::default());
        renderer.ensure_core(device, &mut UploadQueue::new());
        let core = renderer.core.as_ref().expect("renderer core");
        let key = PipelineKey {
            shader: ShaderHandle::STANDARD,
            cooked_shader: CookedShaderKey::Public,
            mesh_layout: 0,
            state: Default::default(),
            group2: Group2Key::None,
            target: TargetKey {
                color: wgpu::TextureFormat::Rgba8Unorm,
                depth: None,
                samples: 1,
                oit: false,
            },
            depth_only: false,
        };
        let pipelines = &mut renderer.pipelines;
        pipelines.prepared.insert(
            key.clone(),
            Prepared::worker_failure(WorkerError::MissingResult),
        );

        let mut errors = Vec::new();
        let mut stats = RenderStats::default();
        for _ in 0..2 {
            assert_eq!(
                resolve_pipeline(
                    device,
                    core,
                    &[],
                    pipelines,
                    key.clone(),
                    &mut stats,
                    &mut errors
                ),
                None
            );
        }
        assert_eq!(errors, [RenderError::from(WorkerError::MissingResult)]);
        assert_eq!(stats.pipelines_created, 0);
        assert_eq!(pipelines.find(&key), None);
        pipelines.discard_prepared();
        assert!(!pipelines.prepared.contains_key(&key));
    }
}
