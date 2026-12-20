//! Two small built-in painters: a clear colour, and a turning triangle whose parameters are
//! staged each frame through the [`UploadSink`]. They are examples of the seam and smoke tests of
//! a host application, not a renderer.
//!
//! Both are restricted painters: they use only [`ext`] (no `unsafe`, no wgpu object), which is
//! all a painter of this kind needs.
use engine_render::ext;

use crate::UploadSink;
use crate::painter::{PaintError, PaintFrame, Painter};
use crate::time::Nanos;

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

/// A pass that clears `view` to `colour`.
fn clear_pass<'r>(
    recorder: &'r mut ext::Recorder<'_>,
    view: ext::TextureViewRef<'_>,
    colour: wgpu::Color,
) -> ext::RenderPass<'r> {
    recorder.render_pass(&ext::RenderPassDesc {
        label: Some("engine-ios clear"),
        color: &[Some(ext::ColorAttachment {
            view,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(colour),
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil: None,
    })
}

impl Painter for ClearPainter {
    fn device_ready(&mut self, _: ext::Gpu<'_>, _: wgpu::TextureFormat) {
        self.dirty = true;
    }

    fn device_lost(&mut self) {}

    fn wants_frame(&mut self) -> bool {
        self.dirty
    }

    fn encode(&mut self, frame: &mut PaintFrame<'_>) -> Result<(), PaintError> {
        let (view, colour) = (frame.target.view, self.colour);
        frame.record("engine-ios clear", |recorder| {
            drop(clear_pass(recorder, view, colour));
        })?;
        self.dirty = false;
        Ok(())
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
    pipeline: ext::RenderPipeline,
    params: ext::Buffer,
    bind_group: ext::BindGroup,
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

    fn build(gpu: ext::Gpu<'_>, format: wgpu::TextureFormat) -> Result<Pipeline, String> {
        let shader = gpu
            .create_shader("engine-ios triangle", include_str!("triangle.wgsl"))
            .map_err(|error| error.to_string())?;
        let pipeline = gpu
            .create_render_pipeline(&ext::RenderPipelineDesc {
                label: Some("engine-ios triangle"),
                layouts: None,
                vertex: (&shader, "vertex_main"),
                fragment: Some((&shader, "fragment_main")),
                vertex_buffers: &[],
                targets: &[Some(format.into())],
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
            })
            .map_err(|error| error.to_string())?;
        let params = gpu.create_buffer(&wgpu::BufferDescriptor {
            label: Some("engine-ios triangle parameters"),
            size: PARAMS_SIZE,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group = gpu
            .create_bind_group(
                Some("engine-ios triangle parameters"),
                &pipeline.bind_group_layout(0),
                &[ext::BindEntry::buffer(0, &params)],
            )
            .map_err(|error| error.to_string())?;
        Ok(Pipeline {
            format,
            pipeline,
            params,
            bind_group,
        })
    }
}

impl Default for TrianglePainter {
    fn default() -> Self {
        Self::new(true)
    }
}

impl Painter for TrianglePainter {
    fn device_ready(&mut self, gpu: ext::Gpu<'_>, format: wgpu::TextureFormat) {
        // A pipeline that fails to build leaves none: `encode` then reports the frame dropped.
        self.pipeline = Self::build(gpu, format).ok();
        self.dirty = true;
    }

    fn device_lost(&mut self) {
        self.pipeline = None;
    }

    fn wants_frame(&mut self) -> bool {
        self.animated || self.dirty
    }

    fn encode(&mut self, frame: &mut PaintFrame<'_>) -> Result<(), PaintError> {
        let target = frame.target;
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
        let background = self.background.colour;
        frame.record("engine-ios triangle", |recorder| {
            let mut pass = clear_pass(recorder, target.view, background);
            pass.set_pipeline(&pipeline.pipeline);
            pass.set_bind_group(0, &pipeline.bind_group, &[]);
            pass.draw(0..3, 0..1);
        })?;
        self.dirty = false;
        Ok(())
    }

    fn upload(&mut self, sink: &UploadSink<'_>) {
        if let Some(pipeline) = &self.pipeline {
            let mut bytes = [0u8; PARAMS_SIZE as usize];
            for (chunk, value) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(self.staged) {
                chunk.copy_from_slice(&value.to_ne_bytes());
            }
            // Refused only for a buffer of an earlier device, which `device_lost` forgets first.
            let _ = sink.write_buffer(&pipeline.params, 0, &bytes);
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
