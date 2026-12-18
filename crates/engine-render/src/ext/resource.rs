use crate::error::{RenderError, ShaderError};
use crate::scope;
use crate::shader::validate_wgsl;

use super::{
    check, BindEntry, BindGroup, BindGroupLayout, BindGroupLayoutRef, BindResource, Buffer,
    ComputePipeline, ComputePipelineDesc, RenderPipeline, RenderPipelineDesc, Sampler,
    ShaderModule, Texture, TextureView,
};

/// Creates GPU resources on the engine's device.
///
/// Handed out per call (its lifetime is the call's), so restricted code
/// cannot keep the device. It has no queue and nothing that leads to one:
/// no command encoder, no polling, no error scopes, no raw shader modules.
#[derive(Clone, Copy, Debug)]
pub struct Gpu<'a> {
    pub(crate) device: &'a wgpu::Device,
    generation: u64,
}

impl<'a> Gpu<'a> {
    /// Wraps `device`, of device generation `generation` (see
    /// [`next_generation`](crate::ext::next_generation)). Only code that holds the device can call it,
    /// so it is safe.
    pub fn new(device: &'a wgpu::Device, generation: u64) -> Self {
        Self { device, generation }
    }

    /// The device generation: handles made through this `Gpu` carry it,
    /// and it changes when the device does (compare it to know when to
    /// re-create resources after device loss).
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// The device's features.
    pub fn features(&self) -> wgpu::Features {
        self.device.features()
    }

    /// The device's limits.
    pub fn limits(&self) -> wgpu::Limits {
        self.device.limits()
    }

    fn check(&self, what: &str, generation: u64) -> Result<(), RenderError> {
        check(what, generation, self.generation).map_err(RenderError::Extension)
    }

    /// Validates `wgsl` on the CPU (naga), then creates the module. Invalid
    /// WGSL, or a module the device rejects, is an error.
    pub fn create_shader(&self, label: &str, wgsl: &str) -> Result<ShaderModule, ShaderError> {
        validate_wgsl(label, wgsl)?;
        let (raw, error) = scope::capture(self.device, || {
            self.device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some(label),
                    source: wgpu::ShaderSource::Wgsl(wgsl.into()),
                })
        });
        match error {
            None => Ok(ShaderModule {
                raw,
                generation: self.generation,
            }),
            Some(message) => Err(ShaderError::Device {
                name: label.to_owned(),
                message,
            }),
        }
    }

    /// Creates a buffer. `mapped_at_creation` is ignored (restricted code
    /// cannot map). Write it with [`Staging::stage_buffer`](crate::ext::Staging::stage_buffer) (it needs
    /// [`wgpu::BufferUsages::COPY_DST`]). An invalid descriptor is a device
    /// error.
    pub fn create_buffer(&self, desc: &wgpu::BufferDescriptor<'_>) -> Buffer {
        Buffer {
            raw: self.device.create_buffer(&wgpu::BufferDescriptor {
                mapped_at_creation: false,
                ..desc.clone()
            }),
            generation: self.generation,
        }
    }

    /// Creates a texture. An invalid descriptor is a device error.
    pub fn create_texture(&self, desc: &wgpu::TextureDescriptor<'_>) -> Texture {
        Texture {
            raw: self.device.create_texture(desc),
            generation: self.generation,
        }
    }

    /// Creates a sampler. An invalid descriptor is a device error.
    pub fn create_sampler(&self, desc: &wgpu::SamplerDescriptor<'_>) -> Sampler {
        Sampler {
            raw: self.device.create_sampler(desc),
            generation: self.generation,
        }
    }

    /// Creates a bind group layout. Invalid entries are a device error.
    pub fn create_bind_group_layout(
        &self,
        label: Option<&str>,
        entries: &[wgpu::BindGroupLayoutEntry],
    ) -> BindGroupLayout {
        BindGroupLayout {
            raw: self
                .device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label, entries }),
            generation: self.generation,
        }
    }

    /// Creates a bind group of `layout`. A layout or resource of an earlier
    /// device is refused ([`RenderError::Extension`]); entries the device
    /// rejects are a [`RenderError::Validation`].
    pub fn create_bind_group<'l>(
        &self,
        label: Option<&str>,
        layout: impl Into<BindGroupLayoutRef<'l>>,
        entries: &[BindEntry<'_>],
    ) -> Result<BindGroup, RenderError> {
        let layout = layout.into();
        self.check("the bind group layout", layout.generation)?;
        for entry in entries {
            entry
                .resource
                .check(self.generation)
                .map_err(RenderError::Extension)?;
        }
        let raw_entries: Vec<wgpu::BindGroupEntry<'_>> = entries
            .iter()
            .map(|entry| wgpu::BindGroupEntry {
                binding: entry.binding,
                resource: entry.resource.raw(),
            })
            .collect();
        let (raw, error) = scope::capture(self.device, || {
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label,
                layout: layout.raw,
                entries: &raw_entries,
            })
        });
        match error {
            None => Ok(BindGroup {
                raw,
                generation: self.generation,
            }),
            Some(message) => Err(RenderError::Validation(message)),
        }
    }

    /// The pipeline layout of `layouts` (checked), if any.
    fn pipeline_layout(
        &self,
        label: Option<&str>,
        layouts: Option<&[BindGroupLayoutRef<'_>]>,
    ) -> Result<Option<wgpu::PipelineLayout>, RenderError> {
        let Some(layouts) = layouts else {
            return Ok(None);
        };
        for layout in layouts {
            self.check("a pipeline's bind group layout", layout.generation)?;
        }
        let groups: Vec<Option<&wgpu::BindGroupLayout>> =
            layouts.iter().map(|layout| Some(layout.raw)).collect();
        Ok(Some(self.device.create_pipeline_layout(
            &wgpu::PipelineLayoutDescriptor {
                label,
                bind_group_layouts: &groups,
                immediate_size: 0,
            },
        )))
    }

    /// Creates a render pipeline. Modules or layouts of an earlier device
    /// are refused ([`RenderError::Extension`]); a pipeline the device
    /// rejects is a [`ShaderError::Device`].
    pub fn create_render_pipeline(
        &self,
        desc: &RenderPipelineDesc<'_>,
    ) -> Result<RenderPipeline, RenderError> {
        self.check("the vertex shader module", desc.vertex.0.generation)?;
        if let Some((module, _)) = desc.fragment {
            self.check("the fragment shader module", module.generation)?;
        }
        let name = desc.label.unwrap_or("render pipeline");
        let ((raw, layout), error) = scope::capture(self.device, || {
            let layout = self.pipeline_layout(desc.label, desc.layouts);
            let raw = layout.as_ref().ok().map(|layout| {
                self.device
                    .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                        label: desc.label,
                        layout: layout.as_ref(),
                        vertex: wgpu::VertexState {
                            module: &desc.vertex.0.raw,
                            entry_point: Some(desc.vertex.1),
                            compilation_options: Default::default(),
                            buffers: desc.vertex_buffers,
                        },
                        primitive: desc.primitive,
                        depth_stencil: desc.depth_stencil.clone(),
                        multisample: desc.multisample,
                        fragment: desc.fragment.map(|(module, entry)| wgpu::FragmentState {
                            module: &module.raw,
                            entry_point: Some(entry),
                            compilation_options: Default::default(),
                            targets: desc.targets,
                        }),
                        multiview_mask: None,
                        cache: None,
                    })
            });
            (raw, layout)
        });
        layout?;
        match (raw, error) {
            (Some(raw), None) => Ok(RenderPipeline {
                raw,
                generation: self.generation,
            }),
            (_, message) => Err(RenderError::Shader(ShaderError::Device {
                name: name.to_owned(),
                message: message.unwrap_or_default(),
            })),
        }
    }

    /// Creates a compute pipeline. A module or layouts of an earlier device
    /// are refused ([`RenderError::Extension`]); a pipeline the device
    /// rejects is a [`ShaderError::Device`].
    pub fn create_compute_pipeline(
        &self,
        desc: &ComputePipelineDesc<'_>,
    ) -> Result<ComputePipeline, RenderError> {
        self.check("the compute shader module", desc.module.generation)?;
        let name = desc.label.unwrap_or("compute pipeline");
        let ((raw, layout), error) = scope::capture(self.device, || {
            let layout = self.pipeline_layout(desc.label, desc.layouts);
            let raw = layout.as_ref().ok().map(|layout| {
                self.device
                    .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: desc.label,
                        layout: layout.as_ref(),
                        module: &desc.module.raw,
                        entry_point: Some(desc.entry_point),
                        compilation_options: Default::default(),
                        cache: None,
                    })
            });
            (raw, layout)
        });
        layout?;
        match (raw, error) {
            (Some(raw), None) => Ok(ComputePipeline {
                raw,
                generation: self.generation,
            }),
            (_, message) => Err(RenderError::Shader(ShaderError::Device {
                name: name.to_owned(),
                message: message.unwrap_or_default(),
            })),
        }
    }

    // trusted: begin
    /// Wraps a buffer made with the raw device (trusted or owner code),
    /// stamped with this generation.
    pub fn adopt_buffer(&self, raw: wgpu::Buffer) -> Buffer {
        Buffer {
            raw,
            generation: self.generation,
        }
    }

    /// Wraps a texture view made with the raw device.
    pub fn adopt_texture_view(&self, raw: wgpu::TextureView) -> TextureView {
        TextureView {
            raw,
            generation: self.generation,
        }
    }

    /// Wraps a bind group made with the raw device.
    pub fn adopt_bind_group(&self, raw: wgpu::BindGroup) -> BindGroup {
        BindGroup {
            raw,
            generation: self.generation,
        }
    }

    /// Wraps a bind group layout made with the raw device.
    pub fn adopt_bind_group_layout(&self, raw: wgpu::BindGroupLayout) -> BindGroupLayout {
        BindGroupLayout {
            raw,
            generation: self.generation,
        }
    }
    // trusted: end
}

impl<'a> BindResource<'a> {
    fn check(&self, current: u64) -> Result<(), String> {
        match self {
            BindResource::Buffer { buffer, .. } => {
                check("a bound buffer", buffer.generation, current)
            }
            BindResource::TextureView(view) => {
                check("a bound texture view", view.generation, current)
            }
            BindResource::Sampler(sampler) => check("a bound sampler", sampler.generation, current),
        }
    }

    fn raw(&self) -> wgpu::BindingResource<'a> {
        match *self {
            BindResource::Buffer {
                buffer,
                offset,
                size,
            } => wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: buffer.raw,
                offset,
                size,
            }),
            BindResource::TextureView(view) => wgpu::BindingResource::TextureView(view.raw),
            BindResource::Sampler(sampler) => wgpu::BindingResource::Sampler(&sampler.raw),
        }
    }
}
