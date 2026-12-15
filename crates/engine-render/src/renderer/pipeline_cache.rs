//! The render pipeline cache: interned mesh layouts, pipeline layouts,
//! storage-buffer bind group layouts and the pipelines themselves
//! (failures included).

use std::collections::HashMap;

use super::mirrors::{lookup, ShaderMirror};
use super::shared::Core;
use super::RenderStats;
use crate::error::{RenderError, ShaderError};
use crate::material::BlendMode;
use crate::pipeline::{self, Group2Key, MeshLayoutKey, PipelineDesc, PipelineKey};
use crate::scope;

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
    /// Pipeline layouts by group-2 layout and immediate data size.
    pub(super) layouts: HashMap<(Group2Key, u32), wgpu::PipelineLayout>,
    mesh_layouts: HashMap<MeshLayoutKey, u32>,
    mesh_layout_list: Vec<MeshLayoutKey>,
    pub(super) buffer_layouts: [Option<wgpu::BindGroupLayout>; 5],
    pub(super) epoch: u64,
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
        self.epoch += 1;
    }
}

/// Finds or creates the pipeline for `key`. Failures are cached too, so a
/// broken pipeline is reported once rather than every frame.
pub(super) fn resolve_pipeline(
    device: &wgpu::Device,
    core: &Core,
    shaders: &[Option<ShaderMirror>],
    pipelines: &mut Pipelines,
    key: PipelineKey,
    stats: &mut RenderStats,
    errors: &mut Vec<RenderError>,
) -> Option<u32> {
    if let Some(&index) = pipelines.map.get(&key) {
        return pipelines.entries[index as usize]
            .pipeline
            .as_ref()
            .map(|_| index);
    }
    let index = pipelines.entries.len() as u32;
    let oit_entry = oit_entry(&key);
    let mut entry = PipelineEntry {
        pipeline: None,
        needs_defaults: false,
        immediate_size: 0,
        stage: match (oit_entry, key.state.blend) {
            (Some(_), _) => DrawStage::Accumulate,
            (None, blend) if blend.is_blended() => DrawStage::Sorted,
            (None, _) => DrawStage::Opaque,
        },
    };
    let shader = lookup(shaders, key.shader.index(), key.shader.generation(), |m| {
        m.generation
    });
    let mesh = pipelines
        .mesh_layout_list
        .get(key.mesh_layout as usize)
        .cloned();
    if let (Some(shader), Some(module), Some(mesh)) =
        (shader, shader.and_then(|s| s.module.as_ref()), mesh)
    {
        // Shaders whose block the device cannot hold have no module (see
        // `sync_shaders`), so this fits.
        let immediate_size = shader.info.immediate_size.unwrap_or(0);
        match pipeline::plan_vertex_inputs(&mesh.layout, &shader.info) {
            Err(message) => errors.push(RenderError::Shader(ShaderError::Interface {
                name: shader.info.name.clone(),
                message,
            })),
            Ok(plan) => {
                let group2_layout = match &key.group2 {
                    Group2Key::None => None,
                    Group2Key::Buffers(n) => Some(pipelines.buffer_layout(device, *n).clone()),
                    Group2Key::Raw(layout) => Some(layout.clone()),
                };
                let (pipeline, error) = scope::capture(device, || {
                    // In the scope too: a raw bind group layout of another
                    // (lost) device fails here.
                    let layout = pipelines
                        .layouts
                        .entry((key.group2.clone(), immediate_size))
                        .or_insert_with(|| {
                            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                                label: Some("engine material pipeline"),
                                bind_group_layouts: &[
                                    Some(&core.frame_layout),
                                    Some(&core.material_layout),
                                    group2_layout.as_ref(),
                                    Some(&core.shadow_layout),
                                ],
                                immediate_size,
                            })
                        })
                        .clone();
                    pipeline::create_render_pipeline(
                        device,
                        &PipelineDesc {
                            label: &shader.info.name,
                            module,
                            msl_fragment: shader.msl_fragment.as_ref(),
                            info: &shader.info,
                            layout: &layout,
                            mesh: &mesh,
                            plan: &plan,
                            state: &key.state,
                            target: &key.target,
                            depth_only: key.depth_only,
                            oit_entry,
                        },
                    )
                });
                match error {
                    None => {
                        entry.pipeline = Some(pipeline);
                        entry.needs_defaults = !plan.defaults.is_empty();
                        entry.immediate_size = immediate_size;
                        stats.pipelines_created += 1;
                    }
                    Some(message) => errors.push(RenderError::Shader(ShaderError::Device {
                        name: shader.info.name.clone(),
                        message,
                    })),
                }
            }
        }
    }
    let ok = entry.pipeline.is_some();
    pipelines.entries.push(entry);
    pipelines.map.insert(key, index);
    ok.then_some(index)
}
