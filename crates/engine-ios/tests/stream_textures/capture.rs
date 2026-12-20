use std::sync::{Arc, Mutex};

use engine_ios::{diagnostics, now, status, time::Nanos};
use engine_render::{FrameContext, FrameHooks, FullscreenPass, FullscreenPassDesc, ext};
use objc2_metal::MTLBuffer;

use super::SIDE;

pub(super) const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const IMAGE_BYTES: u64 = SIDE as u64 * SIDE as u64 * 4;
const CAPTURE_SHADER: &str = r"
@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> pixels: array<u32>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let extent = textureDimensions(source);
    if all(id.xy < extent) {
        pixels[id.y * extent.x + id.x] = pack4x8unorm(textureLoad(source, vec2<i32>(id.xy), 0));
    }
}
";
const PRESENT_SHADER: &str = r"
@group(0) @binding(0) var source: texture_2d<f32>;
@fragment fn fs_main(input: FullscreenVertex) -> @location(0) vec4<f32> {
    return fullscreen_output(textureLoad(source, vec2<i32>(input.position.xy), 0));
}
";

pub(super) type Captures = Arc<Mutex<Option<Readback>>>;

pub(super) struct Readback {
    _buffer: wgpu::Buffer,
    address: usize,
    recorded: Nanos,
}

impl Readback {
    pub(super) fn completed_pixels(&self) -> Option<Vec<u8>> {
        self.completed_pixels_after(None)
    }

    pub(super) fn completed_pixels_after(&self, after: Option<Nanos>) -> Option<Vec<u8>> {
        if after.is_some_and(|boundary| self.recorded <= boundary) {
            return None;
        }
        let host = status();
        let proof = diagnostics()?;
        if host.last_present? < self.recorded
            || proof.ledger.errored != 0
            || proof.ledger.missing.is_some()
            || proof.ledger.completed != proof.ledger.committed
            || proof.frames_in_flight != 0
            || !proof.ledger.recent_epochs.iter().any(|epoch| {
                epoch.last_commit >= self.recorded && epoch.last_finished >= epoch.last_commit
            })
        {
            return None;
        }
        // SAFETY: this allocation is owned by the capture and written only in its frame's
        // command buffer. The host proves the corresponding present and all commits completed.
        let mapped =
            unsafe { std::slice::from_raw_parts(self.address as *const u8, IMAGE_BYTES as usize) };
        Some(mapped.to_vec())
    }
}

pub(super) struct CaptureColor(pub(super) Captures);

impl FrameHooks for CaptureColor {
    fn intermediate_format(&self) -> Option<wgpu::TextureFormat> {
        Some(FORMAT)
    }

    fn after_main_pass(&mut self, ctx: &mut FrameContext<'_>) {
        // SAFETY: the test allocates diagnostic resources and records in this frame's
        // host-owned encoder. It never accesses the queue or submits its own commands.
        let frame = unsafe { ctx.trusted() };
        let shader = frame
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("cooked texture test readback"),
                source: wgpu::ShaderSource::Wgsl(CAPTURE_SHADER.into()),
            });
        let pipeline = frame
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("cooked texture test readback"),
                layout: None,
                module: &shader,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
        let buffer = |usage| {
            frame.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("cooked texture test readback"),
                size: IMAGE_BYTES,
                usage,
                mapped_at_creation: false,
            })
        };
        let storage = buffer(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
        let result = buffer(wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ);
        let group = frame.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cooked texture test readback"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(frame.scene_color),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: storage.as_entire_binding(),
                },
            ],
        });
        {
            let mut pass = frame.encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(SIDE.div_ceil(8), SIDE.div_ceil(8), 1);
        }
        frame
            .encoder
            .copy_buffer_to_buffer(&storage, 0, &result, 0, IMAGE_BYTES);
        // SAFETY: only inspect the Metal shared readback allocation. The buffer is held by
        // Readback and CPU access only occurs after the host proves the frame completed.
        let native = unsafe { result.as_hal::<wgpu::hal::api::Metal>() }.expect("Metal readback");
        let address = native.raw_handle().contents().as_ptr() as usize;
        drop(native);
        *self.0.lock().unwrap() = Some(Readback {
            _buffer: result,
            address,
            recorded: now(),
        });

        let mut pass = FullscreenPass::new(
            ctx.gpu,
            &FullscreenPassDesc {
                label: "present captured cooked scene",
                fragment_wgsl: PRESENT_SHADER,
                fragment_entry: None,
                format: ctx.output_format,
                blend: None,
                bind_group_layouts: None,
            },
        )
        .unwrap();
        let layout = pass.bind_group_layout(0).unwrap();
        let group = ctx
            .gpu
            .create_bind_group(
                Some("present captured cooked scene"),
                &layout,
                &[ext::BindEntry::texture_view(0, ctx.scene_color)],
            )
            .unwrap();
        pass.draw_to_output(ctx, &[(&group).into()], Some(wgpu::Color::BLACK))
            .unwrap();
    }
}
