//! Building blocks for application GPU work inside frame hooks:
//! [`FullscreenPass`] (post-processing) and [`ComputeTask`] (compute
//! dispatches).

use crate::error::ShaderError;
use crate::scope;
use crate::shader::{find_entry, validate_wgsl};

/// WGSL prepended to every [`FullscreenPass`] fragment shader: the vertex
/// entry point `vs_fullscreen` (one triangle covering the target, no vertex
/// buffer) and its output struct `FullscreenVertex { position, uv }` with
/// `uv` in 0..1, origin top-left.
pub const FULLSCREEN_VERTEX_WGSL: &str = "
struct FullscreenVertex {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_fullscreen(@builtin(vertex_index) index: u32) -> FullscreenVertex {
    let uv = vec2<f32>(f32((index << 1u) & 2u), f32(index & 2u));
    var out: FullscreenVertex;
    out.position = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
    out.uv = uv;
    return out;
}
";

/// Description of a [`FullscreenPass`].
#[derive(Clone, Debug)]
pub struct FullscreenPassDesc<'a> {
    /// Debug label (also used in error messages).
    pub label: &'a str,
    /// WGSL containing the fragment entry point. It is appended to
    /// [`FULLSCREEN_VERTEX_WGSL`], so it can take `FullscreenVertex` as
    /// input.
    pub fragment_wgsl: &'a str,
    /// Fragment entry point; `None` = `fs_main` or the only fragment entry.
    pub fragment_entry: Option<&'a str>,
    /// Output format.
    pub format: wgpu::TextureFormat,
    /// Blend state (`None` = replace).
    pub blend: Option<wgpu::BlendState>,
    /// Explicit bind group layouts (e.g. including
    /// [`FrameContext::frame_globals_layout`](crate::FrameContext)); `None`
    /// derives them from the shader.
    pub bind_group_layouts: Option<&'a [&'a wgpu::BindGroupLayout]>,
}

/// A fullscreen-triangle render pass (no vertex buffer, no depth), the
/// building block for post-processing.
#[derive(Debug)]
pub struct FullscreenPass {
    pipeline: wgpu::RenderPipeline,
    format: wgpu::TextureFormat,
}

fn device_error(name: &str, message: String) -> ShaderError {
    ShaderError::Device {
        name: name.to_owned(),
        message,
    }
}

fn pipeline_layout(
    device: &wgpu::Device,
    label: &str,
    layouts: Option<&[&wgpu::BindGroupLayout]>,
) -> Option<wgpu::PipelineLayout> {
    layouts.map(|layouts| {
        let layouts: Vec<Option<&wgpu::BindGroupLayout>> =
            layouts.iter().map(|l| Some(*l)).collect();
        device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(label),
            bind_group_layouts: &layouts,
            immediate_size: 0,
        })
    })
}

impl FullscreenPass {
    /// Validates the shader on the CPU and creates the pipeline. Invalid
    /// WGSL or a pipeline the device rejects is an error, not a panic.
    pub fn new(device: &wgpu::Device, desc: &FullscreenPassDesc<'_>) -> Result<Self, ShaderError> {
        let source = format!("{FULLSCREEN_VERTEX_WGSL}\n{}", desc.fragment_wgsl);
        let module = validate_wgsl(desc.label, &source)?;
        let missing = || ShaderError::MissingEntryPoint {
            name: desc.label.to_owned(),
            stage: desc.fragment_entry.unwrap_or("fragment").to_owned(),
        };
        let entry = match desc.fragment_entry {
            Some(name) => module
                .entry_points
                .iter()
                .find(|e| e.stage == naga::ShaderStage::Fragment && e.name == name),
            None => find_entry(&module, naga::ShaderStage::Fragment, "fs_main")
                .map_err(|()| missing())?,
        }
        .ok_or_else(missing)?
        .name
        .clone();
        let (pipeline, error) = scope::capture(device, || {
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(desc.label),
                source: wgpu::ShaderSource::Wgsl(source.as_str().into()),
            });
            let layout = pipeline_layout(device, desc.label, desc.bind_group_layouts);
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(desc.label),
                layout: layout.as_ref(),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_fullscreen"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(&entry),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: desc.format,
                        blend: desc.blend,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        });
        if let Some(message) = error {
            return Err(device_error(desc.label, message));
        }
        Ok(Self {
            pipeline,
            format: desc.format,
        })
    }

    /// The layout of bind group `index` (derived or explicit).
    pub fn bind_group_layout(&self, index: u32) -> wgpu::BindGroupLayout {
        self.pipeline.get_bind_group_layout(index)
    }

    /// The output format.
    pub fn format(&self) -> wgpu::TextureFormat {
        self.format
    }

    /// The render pipeline.
    pub fn pipeline(&self) -> &wgpu::RenderPipeline {
        &self.pipeline
    }

    /// Records the pass: binds `bind_groups` at groups 0.. and draws the
    /// fullscreen triangle into `target`, clearing it first if `clear` is
    /// `Some`.
    pub fn draw(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        bind_groups: &[&wgpu::BindGroup],
        clear: Option<wgpu::Color>,
    ) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("fullscreen pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: clear.map_or(wgpu::LoadOp::Load, wgpu::LoadOp::Clear),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.pipeline);
        for (i, group) in bind_groups.iter().enumerate() {
            pass.set_bind_group(i as u32, Some(*group), &[]);
        }
        pass.draw(0..3, 0..1);
    }
}

/// A compute pipeline built from WGSL, dispatched from a frame hook.
#[derive(Debug)]
pub struct ComputeTask {
    pipeline: wgpu::ComputePipeline,
    label: String,
}

impl ComputeTask {
    /// Validates `wgsl` on the CPU and creates a compute pipeline for
    /// `entry_point`. `bind_group_layouts` = `None` derives the layouts
    /// from the shader.
    pub fn new(
        device: &wgpu::Device,
        label: &str,
        wgsl: &str,
        entry_point: &str,
        bind_group_layouts: Option<&[&wgpu::BindGroupLayout]>,
    ) -> Result<Self, ShaderError> {
        let module = validate_wgsl(label, wgsl)?;
        if !module
            .entry_points
            .iter()
            .any(|e| e.stage == naga::ShaderStage::Compute && e.name == entry_point)
        {
            return Err(ShaderError::MissingEntryPoint {
                name: label.to_owned(),
                stage: entry_point.to_owned(),
            });
        }
        let (pipeline, error) = scope::capture(device, || {
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(wgsl.into()),
            });
            let layout = pipeline_layout(device, label, bind_group_layouts);
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: layout.as_ref(),
                module: &shader,
                entry_point: Some(entry_point),
                compilation_options: Default::default(),
                cache: None,
            })
        });
        if let Some(message) = error {
            return Err(device_error(label, message));
        }
        Ok(Self {
            pipeline,
            label: label.to_owned(),
        })
    }

    /// The layout of bind group `index` (derived or explicit).
    pub fn bind_group_layout(&self, index: u32) -> wgpu::BindGroupLayout {
        self.pipeline.get_bind_group_layout(index)
    }

    /// The compute pipeline.
    pub fn pipeline(&self) -> &wgpu::ComputePipeline {
        &self.pipeline
    }

    /// Records one compute pass dispatching `workgroups` with
    /// `bind_groups` bound at groups 0...
    pub fn dispatch(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        bind_groups: &[&wgpu::BindGroup],
        workgroups: [u32; 3],
    ) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(&self.label),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        for (i, group) in bind_groups.iter().enumerate() {
            pass.set_bind_group(i as u32, Some(*group), &[]);
        }
        pass.dispatch_workgroups(workgroups[0], workgroups[1], workgroups[2]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fullscreen_vertex_prelude_validates() {
        let src = format!(
            "{FULLSCREEN_VERTEX_WGSL}
            @fragment fn fs_main(v: FullscreenVertex) -> @location(0) vec4<f32> {{
                return vec4<f32>(v.uv, 0.0, 1.0);
            }}"
        );
        let module = validate_wgsl("fullscreen", &src).unwrap();
        assert!(
            find_entry(&module, naga::ShaderStage::Vertex, "vs_fullscreen")
                .unwrap()
                .is_some()
        );
        assert!(!crate::shader::contains_private_var(FULLSCREEN_VERTEX_WGSL));
    }
}
