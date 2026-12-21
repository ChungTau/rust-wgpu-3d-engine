//! Shared parameter storage for large runs of ordinary opaque Unlit draws.

use std::collections::{HashMap, hash_map::Entry};
use std::num::NonZeroU64;

use crate::draw_list::{self, Batch};
use crate::error::RenderError;
use crate::handle::ShaderHandle;
use crate::material::{BlendMode, Material, RenderState};
use crate::pipeline::{self, PipelineDesc, TargetKey};
use crate::scene::{MaterialEntry, Scene};
use crate::scope;
use crate::shader::UNLIT_WGSL;
use crate::uniforms::StandardParams;
use crate::upload::UploadQueue;

use super::super::mirrors::{MaterialMirror, Mirrors, SyncInstrumentation, lookup};
use super::super::pipeline_cache::Pipelines;
use super::super::shared::{Core, create_buffer};
use super::super::{RenderStats, Renderer};
use super::create_material_params;

pub(in crate::renderer) const PARAMS_BYTES: usize = size_of::<StandardParams>();
const MIN_BATCHES: usize = 128;
const MAX_WRITES: usize = 16;
const MAX_BYTES: u64 = 4 * 1024 * 1024;
const _: () = assert!(PARAMS_BYTES == 32);

#[derive(Default)]
pub(in crate::renderer) struct Table {
    shared: Option<Shared>,
    unsupported: bool,
    allocation: Option<Allocation>,
    scene: Option<u64>,
    resident: Vec<Span>,
    spans: Vec<Span>,
    runs: Vec<Run>,
}

struct Shared {
    layout: wgpu::BindGroupLayout,
    pipeline_layout: wgpu::PipelineLayout,
    module: wgpu::ShaderModule,
    pipelines: HashMap<Key, Option<wgpu::RenderPipeline>>,
}

struct Allocation {
    buffer: wgpu::Buffer,
    group: wgpu::BindGroup,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Key {
    mesh_layout: u32,
    state: RenderState,
    target: TargetKey,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Span {
    material: u32,
    generation: u32,
    binding_revision: u64,
    revision: u64,
    first: u32,
    count: u32,
}

pub(in crate::renderer) struct Run {
    pub(in crate::renderer) start_batch: usize,
    pub(in crate::renderer) end_batch: usize,
    pub(in crate::renderer) count: u32,
    key: Key,
    legacy_pipeline: u32,
    mesh: u32,
}

pub(in crate::renderer) fn compatible(material: &Material) -> bool {
    material.shader == ShaderHandle::UNLIT
        && material.render_state.blend == BlendMode::Opaque
        && material.render_state.color_write
        && material.textures.iter().all(Option::is_none)
        && material.buffers.is_empty()
        && material.raw_bind_group.is_none()
        && material.params.len() == PARAMS_BYTES
}

fn capacity(limits: &wgpu::Limits) -> u64 {
    if limits.max_bind_groups < 4
        || limits.max_bindings_per_bind_group < 3
        || limits.max_storage_buffers_per_shader_stage == 0
        || limits.max_inter_stage_shader_variables < 3
    {
        return 0;
    }
    let bytes = MAX_BYTES
        .min(limits.max_buffer_size)
        .min(limits.max_storage_buffer_binding_size);
    bytes / PARAMS_BYTES as u64 * PARAMS_BYTES as u64
}

impl Renderer {
    /// Diagnostic control for the ordinary Unlit material table.
    #[doc(hidden)]
    pub fn set_unlit_material_table(&mut self, enabled: bool) {
        self.unlit_table_enabled = enabled;
    }

    pub(in crate::renderer) fn wants_unlit_table(
        &self,
        device: &wgpu::Device,
        scene: &Scene,
    ) -> bool {
        let budget = self.resource_budget();
        self.unlit_table_enabled
            && budget.ordinary_upload_bytes_per_frame.is_none()
            && budget.renderer_gpu_bytes.is_none()
            && budget.material_pipelines.is_none()
            && !draw_list::reference()
            && self.streaming.is_none()
            && self.settings.shadow_map_size == 0
            && self.settings.local_shadow_map_size == 0
            && !self.settings.depth_prepass
            && !self.settings.occlusion_culling
            && !self.settings.order_independent_transparency
            && scene
                .ambient_occlusion()
                .is_none_or(|ao| ao.intensity <= 0.0)
            && scene.material_count() >= MIN_BATCHES
            && self
                .core
                .as_ref()
                .is_some_and(|core| !core.unlit_table.unsupported)
            && capacity(&device.limits()) >= (MIN_BATCHES * PARAMS_BYTES) as u64
    }

    pub(in crate::renderer) fn prepare_unlit_table(
        &mut self,
        device: &wgpu::Device,
        scene: &Scene,
        target: TargetKey,
        uploads: &mut UploadQueue,
        stats: &mut RenderStats,
    ) -> Result<(), RenderError> {
        let enabled = self.wants_unlit_table(device, scene);
        let Some(core) = &mut self.core else {
            return Ok(());
        };
        let mut table = std::mem::take(&mut core.unlit_table);
        table.runs.clear();
        let result = if enabled && self.draw_batches.len() >= MIN_BATCHES {
            table.prepare(
                device,
                scene,
                target,
                uploads,
                core,
                &self.mirrors,
                &self.pipelines,
                &self.draw_batches,
                !self.deferred.is_empty(),
                &mut stats.pipelines_created,
            )
        } else {
            Ok(())
        };
        core.unlit_table = table;
        result?;

        if self.mirrors.deferred_unlit_params {
            let legacy = LegacyUnlit {
                device,
                core,
                instrumentation: &self.mirrors.instrumentation,
            };
            if !enabled || core.unlit_table.unsupported {
                // Legacy-only frames can consume a material outside the
                // camera draw list (for example, through a shadow pass).
                for (index, generation, entry) in scene.materials.iter() {
                    let Some(Some(mirror)) = self.mirrors.materials.get_mut(index as usize) else {
                        continue;
                    };
                    if mirror.generation == generation {
                        legacy.refresh(mirror, entry, uploads)?;
                    }
                }
                self.mirrors.deferred_unlit_params = false;
            } else {
                // Within compatible frames, refresh only the gaps that use
                // legacy binds. Hidden materials stay pending until used.
                let mut start = 0;
                let gaps = core
                    .unlit_table
                    .runs
                    .iter()
                    .map(|run| (run.start_batch, run.end_batch))
                    .chain(std::iter::once((
                        self.draw_batches.len(),
                        self.draw_batches.len(),
                    )));
                for (end, next_start) in gaps {
                    for batch in &self.draw_batches[start..end] {
                        let Some(Some(mirror)) =
                            self.mirrors.materials.get_mut(batch.material as usize)
                        else {
                            continue;
                        };
                        if mirror.legacy_params_dirty
                            && let Some(entry) =
                                scene.materials.get(batch.material, mirror.generation)
                        {
                            legacy.refresh(mirror, entry, uploads)?;
                        }
                    }
                    start = next_start;
                }
            }
        }
        Ok(())
    }
}

struct LegacyUnlit<'a> {
    device: &'a wgpu::Device,
    core: &'a Core,
    instrumentation: &'a SyncInstrumentation,
}

impl LegacyUnlit<'_> {
    fn refresh(
        &self,
        mirror: &mut MaterialMirror,
        entry: &MaterialEntry,
        uploads: &mut UploadQueue,
    ) -> Result<(), RenderError> {
        if !mirror.legacy_params_dirty {
            return Ok(());
        }
        if let Some(params) = &mirror.params {
            uploads.stage_buffer(params, 0, &entry.material.params)?;
        } else {
            let gpu = mirror
                .gpu
                .as_mut()
                .filter(|gpu| gpu.has_deferred_unlit() && compatible(&entry.material))
                .ok_or_else(|| {
                    RenderError::Validation(
                        "deferred Unlit mirror no longer matches its material".into(),
                    )
                })?;
            let (resources, error) = scope::capture(self.device, || {
                let params = create_material_params(self.device);
                self.instrumentation.material_bind_group_created();
                let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("material"),
                    layout: self.core.unlit_material_layout(self.device),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: params.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(&self.core.white_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::Sampler(&self.core.default_sampler),
                        },
                    ],
                });
                (params, group)
            });
            if let Some(message) = error {
                return Err(RenderError::Validation(message));
            }
            let (params, group) = resources;
            uploads.stage_buffer(&params, 0, &entry.material.params)?;
            gpu.bind_legacy_unlit(group);
            mirror.params = Some(params);
        }
        mirror.legacy_params_dirty = false;
        Ok(())
    }
}

impl Table {
    pub(in crate::renderer) fn runs(&self) -> &[Run] {
        &self.runs
    }

    pub(in crate::renderer) fn binding(
        &self,
        run: &Run,
    ) -> Option<(&wgpu::RenderPipeline, &wgpu::BindGroup)> {
        let pipeline = self.shared.as_ref()?.pipelines.get(&run.key)?.as_ref()?;
        Some((pipeline, &self.allocation.as_ref()?.group))
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare(
        &mut self,
        device: &wgpu::Device,
        scene: &Scene,
        target: TargetKey,
        uploads: &mut UploadQueue,
        core: &Core,
        mirrors: &Mirrors,
        pipelines: &Pipelines,
        batches: &[Batch],
        deferred: bool,
        pipelines_created: &mut u32,
    ) -> Result<(), RenderError> {
        self.spans.clear();
        let max_bytes = capacity(&device.limits());
        let unlit = ShaderHandle::UNLIT;
        let Some(shader) = lookup(&mirrors.shaders, unlit.index(), unlit.generation(), |s| {
            s.generation
        }) else {
            return Ok(());
        };
        if shader.msl_fragment.is_some() {
            return Ok(());
        }
        let mut last_pipeline = None;
        let mut pipeline_ready = false;
        for (position, batch) in batches.iter().enumerate() {
            if batch.immediates.is_some() || batch.prepass.is_some() || batch.cull {
                continue;
            }
            let Some(mirror) = mirrors
                .materials
                .get(batch.material as usize)
                .and_then(Option::as_ref)
            else {
                continue;
            };
            let Some(gpu) = &mirror.gpu else {
                continue;
            };
            let Some(entry) = scene.materials.get(batch.material, mirror.generation) else {
                continue;
            };
            if !compatible(&entry.material) || gpu.cooked_epoch().is_some() {
                continue;
            }
            let Some(mesh) = mirrors
                .meshes
                .get(batch.mesh as usize)
                .and_then(Option::as_ref)
            else {
                continue;
            };
            let end = batch.first_instance + batch.instance_count;
            if u64::from(end) * PARAMS_BYTES as u64 > max_bytes {
                break;
            }
            let key = Key {
                mesh_layout: mesh.mesh_layout,
                state: gpu.state,
                target,
            };
            if last_pipeline != Some(batch.pipeline) {
                last_pipeline = Some(batch.pipeline);
                if self.shared.is_none() {
                    self.shared = Shared::new(device, core);
                }
                let Some(shared) = &mut self.shared else {
                    self.unsupported = true;
                    self.runs.clear();
                    return Ok(());
                };
                pipeline_ready = shared.prepare_pipeline(
                    device,
                    pipelines,
                    &shader.info,
                    key,
                    pipelines_created,
                );
            }
            if !pipeline_ready {
                continue;
            }
            self.spans.push(Span {
                material: batch.material,
                generation: mirror.generation,
                binding_revision: entry.binding_revision,
                revision: entry.revision,
                first: batch.first_instance,
                count: batch.instance_count,
            });
            if let Some(run) = self.runs.last_mut()
                && run.end_batch == position
                && run.legacy_pipeline == batch.pipeline
                && run.mesh == batch.mesh
            {
                run.end_batch += 1;
                run.count += batch.instance_count;
            } else {
                self.runs.push(Run {
                    start_batch: position,
                    end_batch: position + 1,
                    count: batch.instance_count,
                    key,
                    legacy_pipeline: batch.pipeline,
                    mesh: batch.mesh,
                });
            }
        }
        if self.spans.len() < MIN_BATCHES {
            self.runs.clear();
            return Ok(());
        }
        let Some(last) = self.spans.last() else {
            return Ok(());
        };
        let len = (last.first + last.count) as usize * PARAMS_BYTES;

        // A deferred upload can still target the old buffer. The older
        // commands and upload batch keep it alive after we replace it.
        if deferred
            || self
                .allocation
                .as_ref()
                .is_none_or(|a| a.buffer.size() < len as u64)
        {
            let bytes = (len as u64).next_power_of_two().min(max_bytes);
            let Some(shared) = &self.shared else {
                self.runs.clear();
                return Ok(());
            };
            self.allocation = Some(shared.allocate(device, core, bytes));
            mirrors.instrumentation.material_bind_group_created();
            self.scene = None;
        }
        let mut ranges = [(0, 0); MAX_WRITES];
        let previous = (self.scene == Some(scene.id())).then_some(self.resident.as_slice());
        let count = dirty_ranges(&self.spans, previous, &mut ranges);
        if count != 0 {
            let Some(allocation) = &self.allocation else {
                self.runs.clear();
                return Ok(());
            };
            for &(first, end) in &ranges[..count] {
                let spans = &self.spans[first..end];
                let Some(last) = spans.last() else {
                    continue;
                };
                let base = spans[0].first as usize * PARAMS_BYTES;
                let bytes = (last.first + last.count) as usize * PARAMS_BYTES - base;
                let mut complete = true;
                uploads.stage_buffer_with(&allocation.buffer, base as u64, bytes, |dst| {
                    for span in spans {
                        let Some(entry) = scene.materials.get(span.material, span.generation)
                        else {
                            complete = false;
                            return;
                        };
                        let start = span.first as usize * PARAMS_BYTES - base;
                        let end = start + span.count as usize * PARAMS_BYTES;
                        for slot in dst[start..end].as_chunks_mut::<PARAMS_BYTES>().0 {
                            slot.copy_from_slice(&entry.material.params);
                        }
                    }
                })?;
                if !complete {
                    self.runs.clear();
                    self.scene = None;
                    return Ok(());
                }
            }
            std::mem::swap(&mut self.resident, &mut self.spans);
            self.scene = Some(scene.id());
        }
        Ok(())
    }
}

/// Adjacent edited instances share one write. Unchanged instances are
/// skipped until fragmentation exceeds the per-frame write cap.
fn dirty_ranges(
    current: &[Span],
    previous: Option<&[Span]>,
    ranges: &mut [(usize, usize); MAX_WRITES],
) -> usize {
    let Some(previous) = previous.filter(|previous| previous.len() == current.len()) else {
        ranges[0] = (0, current.len());
        return 1;
    };
    let mut count = 0;
    let mut instance_end = 0;
    for (index, (new, old)) in current.iter().zip(previous).enumerate() {
        if new == old {
            continue;
        }
        if count > 0 && ranges[count - 1].1 == index && instance_end == new.first {
            ranges[count - 1].1 = index + 1;
        } else if count == MAX_WRITES {
            ranges[0] = (0, current.len());
            return 1;
        } else {
            ranges[count] = (index, index + 1);
            count += 1;
        }
        instance_end = new.first + new.count;
    }
    count
}

impl Shared {
    fn new(device: &wgpu::Device, core: &Core) -> Option<Self> {
        let (interface, _) = UNLIT_WGSL.split_once("// ---- material ----")?;
        let source = format!("{interface}{}", include_str!("unlit_table.wgsl"));
        let (shared, error) = scope::capture(device, || {
            let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Unlit material table"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: NonZeroU64::new(PARAMS_BYTES as u64),
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            });
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Unlit material table"),
                bind_group_layouts: &[
                    Some(&core.frame_layout),
                    Some(&layout),
                    None,
                    Some(&core.shadow_layout),
                ],
                immediate_size: 0,
            });
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("Unlit material table"),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
            Self {
                layout,
                pipeline_layout,
                module,
                pipelines: HashMap::new(),
            }
        });
        error.is_none().then_some(shared)
    }

    fn allocate(&self, device: &wgpu::Device, core: &Core, bytes: u64) -> Allocation {
        let buffer = create_buffer(
            device,
            "Unlit material table",
            bytes,
            wgpu::BufferUsages::STORAGE,
        );
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Unlit material table"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&core.white_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&core.default_sampler),
                },
            ],
        });
        Allocation { buffer, group }
    }

    fn prepare_pipeline(
        &mut self,
        device: &wgpu::Device,
        pipelines: &Pipelines,
        info: &crate::shader::ShaderInfo,
        key: Key,
        pipelines_created: &mut u32,
    ) -> bool {
        match self.pipelines.entry(key) {
            Entry::Occupied(entry) => entry.get().is_some(),
            Entry::Vacant(entry) => {
                let pipeline = pipelines.mesh_layout(key.mesh_layout).and_then(|mesh| {
                    let plan = pipeline::plan_vertex_inputs(&mesh.layout, info).ok()?;
                    let (pipeline, error) = scope::capture(device, || {
                        pipeline::create_render_pipeline(
                            device,
                            &PipelineDesc {
                                label: "Unlit material table",
                                module: &self.module,
                                msl_fragment: None,
                                info,
                                layout: &self.pipeline_layout,
                                mesh,
                                plan: &plan,
                                state: &key.state,
                                target: &key.target,
                                depth_only: false,
                                oit_entry: None,
                            },
                        )
                    });
                    error.is_none().then_some(pipeline)
                });
                *pipelines_created += u32::from(pipeline.is_some());
                entry.insert(pipeline).is_some()
            }
        }
    }
}

#[cfg(test)]
mod tests;

impl Table {
    pub(in crate::renderer) fn allocation_bytes(&self) -> u64 {
        self.allocation
            .as_ref()
            .map_or(0, |allocation| allocation.buffer.size())
    }

    pub(in crate::renderer) fn inventory(
        &self,
        collector: &mut crate::renderer::budget::Collector,
    ) {
        if let Some(allocation) = &self.allocation {
            collector.buffer(&allocation.buffer);
        }
        if let Some(shared) = &self.shared {
            let installed = shared.pipelines.values().flatten().count();
            collector.pipelines(installed, shared.pipelines.len() - installed, 0, 2);
        }
        collector.vec(&self.resident);
        collector.vec(&self.spans);
        collector.vec(&self.runs);
    }
}
