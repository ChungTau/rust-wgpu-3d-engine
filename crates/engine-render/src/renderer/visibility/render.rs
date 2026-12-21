//! Bounded device pipeline cache and the private ID/resolve bindings.

use crate::renderer::precache::metrics::PipelineDevice;

use crate::visibility::VisibilityReason;

use super::shader;

pub(in crate::renderer) struct Pipelines {
    format: wgpu::TextureFormat,
    id: Result<Pipeline, VisibilityReason>,
    resolve: [Option<Result<Pipeline, VisibilityReason>>; 3],
}

#[derive(Clone)]
struct Pipeline {
    layout: wgpu::BindGroupLayout,
    render: wgpu::RenderPipeline,
}

pub(in crate::renderer) struct PassPipelines {
    identify: Pipeline,
    resolve: Pipeline,
}

pub(in crate::renderer) struct PassBindings {
    pub(in crate::renderer) id: [Option<wgpu::BindGroup>; 3],
    pub(in crate::renderer) resolve: wgpu::BindGroup,
}

pub(in crate::renderer) struct BindInput<'a> {
    pub(in crate::renderer) table: &'a wgpu::Buffer,
    pub(in crate::renderer) pages: &'a [&'a wgpu::Buffer],
    pub(in crate::renderer) id: &'a wgpu::TextureView,
    pub(in crate::renderer) depth: &'a wgpu::TextureView,
    pub(in crate::renderer) base: &'a wgpu::TextureView,
    pub(in crate::renderer) sampler: &'a wgpu::Sampler,
}

impl Pipelines {
    pub(in crate::renderer) fn get(
        cache: &mut Option<Box<Self>>,
        device: &wgpu::Device,
        frame: &wgpu::BindGroupLayout,
        format: wgpu::TextureFormat,
        pages: u32,
    ) -> Result<PassPipelines, VisibilityReason> {
        let at = pages
            .checked_sub(1)
            .filter(|&at| at < 3)
            .ok_or(VisibilityReason::Limit)?;
        if cache.as_ref().is_none_or(|set| set.format != format) {
            *cache = Some(Box::new(Self {
                format,
                id: create_pipeline(device, frame, wgpu::TextureFormat::Rg32Uint, 1, true),
                resolve: [const { None }; 3],
            }));
        }
        let set = cache.as_deref_mut().ok_or(VisibilityReason::Pipeline)?;
        let identify = set.id.clone()?;
        let resolve = set.resolve[at as usize]
            .get_or_insert_with(|| create_pipeline(device, frame, format, pages, false))
            .clone()?;
        Ok(PassPipelines { identify, resolve })
    }
}

impl PassPipelines {
    pub(in crate::renderer) fn bind(
        &self,
        device: &wgpu::Device,
        input: BindInput<'_>,
    ) -> Result<PassBindings, VisibilityReason> {
        let (bindings, error) = crate::scope::capture(device, || {
            let id = std::array::from_fn(|index| {
                input.pages.get(index).map(|page| {
                    device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("visibility ID page"),
                        layout: &self.identify.layout,
                        entries: &[buffer(0, input.table), buffer(1, page)],
                    })
                })
            });
            let mut entries = std::array::from_fn::<_, 8, _>(|_| buffer(0, input.table));
            let mut length = 1;
            for (index, page) in input.pages.iter().enumerate() {
                entries[length] = buffer(index as u32 + 1, page);
                length += 1;
            }
            for (index, resource) in [
                wgpu::BindingResource::TextureView(input.id),
                wgpu::BindingResource::TextureView(input.depth),
                wgpu::BindingResource::TextureView(input.base),
                wgpu::BindingResource::Sampler(input.sampler),
            ]
            .into_iter()
            .enumerate()
            {
                entries[length] = wgpu::BindGroupEntry {
                    binding: index as u32 + 4,
                    resource,
                };
                length += 1;
            }
            let resolve = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("visibility resolve products"),
                layout: &self.resolve.layout,
                entries: &entries[..length],
            });
            PassBindings { id, resolve }
        });
        error.map_or(Ok(bindings), |_| Err(VisibilityReason::Pipeline))
    }

    pub(in crate::renderer) fn identify(&self) -> &wgpu::RenderPipeline {
        &self.identify.render
    }

    pub(in crate::renderer) fn resolve(&self) -> &wgpu::RenderPipeline {
        &self.resolve.render
    }
}

fn buffer(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

fn create_pipeline(
    device: &wgpu::Device,
    frame: &wgpu::BindGroupLayout,
    color: wgpu::TextureFormat,
    pages: u32,
    id: bool,
) -> Result<Pipeline, VisibilityReason> {
    let source = if id {
        shader::identify()
    } else {
        shader::resolve(pages)
    }
    .ok_or(VisibilityReason::Pipeline)?;
    let (pipeline, error) = crate::scope::capture(device, || {
        use wgpu::{BindingType, ShaderStages, TextureSampleType};
        let visibility = if id {
            ShaderStages::VERTEX
        } else {
            ShaderStages::FRAGMENT
        };
        let storage = BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty,
            count: None,
        };
        let mut entries = [entry(0, storage); 8];
        let mut length = 1;
        for binding in 1..=pages {
            entries[length] = entry(binding, storage);
            length += 1;
        }
        if !id {
            let sampled = |sample_type| BindingType::Texture {
                sample_type,
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            };
            for (index, ty) in [
                sampled(TextureSampleType::Uint),
                sampled(TextureSampleType::Depth),
                sampled(TextureSampleType::Float { filterable: true }),
                BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            ]
            .into_iter()
            .enumerate()
            {
                entries[length] = entry(index as u32 + 4, ty);
                length += 1;
            }
        }
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("visibility pass resources"),
            entries: &entries[..length],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("visibility pass layout"),
            bind_group_layouts: &[Some(frame), Some(&layout)],
            immediate_size: 0,
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("visibility pass shader"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let slots = [Some(wgpu::VertexBufferLayout {
            array_stride: 4,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &wgpu::vertex_attr_array![0 => Uint32],
        })];
        let render = device.create_feature_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(if id {
                "visibility ID pipeline"
            } else {
                "visibility PBR resolve"
            }),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some(if id {
                    "identify_vertex"
                } else {
                    "resolve_vertex"
                }),
                compilation_options: Default::default(),
                buffers: if id { &slots } else { &[] },
            },
            primitive: wgpu::PrimitiveState {
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: id.then_some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: id.then_some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some(if id {
                    "identify_fragment"
                } else {
                    "resolve_fragment"
                }),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        Pipeline { layout, render }
    });
    error.map_or(Ok(pipeline), |_| Err(VisibilityReason::Pipeline))
}

#[cfg(test)]
mod tests;
