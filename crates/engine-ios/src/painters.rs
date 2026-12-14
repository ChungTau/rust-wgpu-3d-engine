//! Two small built-in painters: a clear colour, and a turning triangle whose parameters are
//! staged each frame through the [`UploadSink`]. They are examples of the seam and smoke tests of
//! a host application, not a renderer.
use crate::painter::{PaintError, PaintTarget, Painter};
use crate::time::Nanos;
use crate::UploadSink;

/// Clears the drawable to one colour. In on-demand mode it wants a frame only when its colour
/// changed or a device became ready.
#[derive(Clone, Debug)]
pub struct ClearPainter {
    colour: wgpu::Color,
    dirty: bool,
}

impl ClearPainter {
    /// A painter that clears to `colour`.
    pub fn new(colour: wgpu::Color) -> Self {
        Self {
            colour,
            dirty: true,
        }
    }

    /// Changes the colour; the next on-demand pass draws it.
    pub fn set_colour(&mut self, colour: wgpu::Color) {
        self.colour = colour;
        self.dirty = true;
    }
}

impl Default for ClearPainter {
    fn default() -> Self {
        Self::new(wgpu::Color {
            r: 0.02,
            g: 0.08,
            b: 0.10,
            a: 1.0,
        })
    }
}

fn clear_pass<'e>(
    encoder: &'e mut wgpu::CommandEncoder,
    view: &wgpu::TextureView,
    colour: wgpu::Color,
) -> wgpu::RenderPass<'e> {
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("engine-ios clear"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(colour),
                store: wgpu::StoreOp::Store,
            },
        })],
        ..Default::default()
    })
}

impl Painter for ClearPainter {
    fn device_ready(&mut self, _: &wgpu::Device, _: wgpu::TextureFormat) {
        self.dirty = true;
    }

    fn device_lost(&mut self) {}

    fn wants_frame(&mut self) -> bool {
        self.dirty
    }

    fn encode(
        &mut self,
        device: &wgpu::Device,
        target: &PaintTarget<'_>,
    ) -> Result<wgpu::CommandBuffer, PaintError> {
        let mut encoder = device.create_command_encoder(&Default::default());
        drop(clear_pass(&mut encoder, target.view, self.colour));
        self.dirty = false;
        Ok(encoder.finish())
    }

    fn upload(&mut self, _: &UploadSink<'_>) {}

    fn frame_dropped(&mut self) {
        self.dirty = true;
    }
}

/// The size of the triangle's parameters: two `vec4<f32>`.
const PARAMS_SIZE: u64 = 32;

/// What the triangle needs on one device.
#[derive(Debug)]
struct Pipeline {
    format: wgpu::TextureFormat,
    pipeline: wgpu::RenderPipeline,
    params: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

/// A triangle on a clear background. When animated it turns, and wants every frame in on-demand
/// mode; otherwise it wants a frame only when something changed.
#[derive(Debug)]
pub struct TrianglePainter {
    background: ClearPainter,
    animated: bool,
    pipeline: Option<Pipeline>,
    start: Option<Nanos>,
    /// The parameters of the frame last encoded, staged by `upload`.
    staged: [f32; 8],
    dirty: bool,
}

impl TrianglePainter {
    /// A triangle that turns if `animated`.
    pub fn new(animated: bool) -> Self {
        Self {
            background: ClearPainter::default(),
            animated,
            pipeline: None,
            start: None,
            staged: [0.0; 8],
            dirty: true,
        }
    }

    /// Starts or stops the turning.
    pub fn set_animated(&mut self, animated: bool) {
        self.animated = animated;
        self.dirty = true;
    }

    fn build(device: &wgpu::Device, format: wgpu::TextureFormat) -> Pipeline {
        let shader = device.create_shader_module(wgpu::include_wgsl!("triangle.wgsl"));
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("engine-ios triangle"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vertex_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fragment_main"),
                compilation_options: Default::default(),
                targets: &[Some(format.into())],
            }),
            primitive: Default::default(),
            multisample: Default::default(),
            depth_stencil: None,
            multiview_mask: None,
            cache: None,
        });
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("engine-ios triangle parameters"),
            size: PARAMS_SIZE,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("engine-ios triangle parameters"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: params.as_entire_binding(),
            }],
        });
        Pipeline {
            format,
            pipeline,
            params,
            bind_group,
        }
    }
}

impl Default for TrianglePainter {
    fn default() -> Self {
        Self::new(true)
    }
}

impl Painter for TrianglePainter {
    fn device_ready(&mut self, device: &wgpu::Device, format: wgpu::TextureFormat) {
        self.pipeline = Some(Self::build(device, format));
        self.dirty = true;
    }

    fn device_lost(&mut self) {
        self.pipeline = None;
    }

    fn wants_frame(&mut self) -> bool {
        self.animated || self.dirty
    }

    fn encode(
        &mut self,
        device: &wgpu::Device,
        target: &PaintTarget<'_>,
    ) -> Result<wgpu::CommandBuffer, PaintError> {
        let Some(pipeline) = self.pipeline.as_ref().filter(|p| p.format == target.format) else {
            return Err(PaintError("no pipeline for this format".to_owned()));
        };
        let start = *self.start.get_or_insert(target.time);
        let seconds = target.time.since(start) as f64 / 1e9;
        let angle = if self.animated {
            (seconds * 0.8 % std::f64::consts::TAU) as f32
        } else {
            0.0
        };
        let aspect = target.width as f32 / target.height.max(1) as f32;
        self.staged = [1.0, 1.0, 1.0, 1.0, angle, aspect, 0.0, 0.0];
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = clear_pass(&mut encoder, target.view, self.background.colour);
            pass.set_pipeline(&pipeline.pipeline);
            pass.set_bind_group(0, &pipeline.bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
        self.dirty = false;
        Ok(encoder.finish())
    }

    fn upload(&mut self, sink: &UploadSink<'_>) {
        if let Some(pipeline) = &self.pipeline {
            let mut bytes = [0u8; PARAMS_SIZE as usize];
            for (chunk, value) in bytes.chunks_exact_mut(4).zip(self.staged) {
                chunk.copy_from_slice(&value.to_ne_bytes());
            }
            sink.write_buffer(&pipeline.params, 0, &bytes);
        }
    }

    fn frame_dropped(&mut self) {
        self.dirty = true;
    }

    fn trim(&mut self) {
        // Nothing of its own is cached beyond the pipeline, which the next frame needs.
        self.dirty = true;
    }
}
