//! GPU tests of the restricted extension boundary: why it exists (a raw wgpu
//! object leads to the queue), that restricted hooks — compiled with
//! `#![forbid(unsafe_code)]` — can still draw, compute and stage, that a handle
//! of an earlier device is refused rather than reaching wgpu, and that the
//! trusted opt-in still reaches raw wgpu.

mod common;

use std::sync::Arc;

use common::*;
use engine_render::prelude::*;
use engine_render::{FrameContext, FrameHooks, FrameStage, FrameStages};

const SIZE: u32 = 32;

/// The threat model of the boundary, as of the pinned wgpu: any wgpu object
/// gives the queue back in safe Rust. If this stops compiling or passing
/// after a wgpu upgrade, re-audit the trusted contract (see the upgrade
/// checklist in `docs/architecture.md`).
#[test]
fn raw_wgpu_objects_recover_the_queue() {
    use engine_render::wgpu::wgc::resource::ParentDevice;

    let Some(context) = context() else { return };
    let device = context.device();
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("route"),
        size: wgpu::Extent3d {
            width: 4,
            height: 4,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = texture.create_view(&Default::default());
    let encoder = device.create_command_encoder(&Default::default());
    let expected = context.queue().as_core().expect("a wgpu-core queue");

    let from_view = wgpu::Queue::from_core(
        view.as_core()
            .expect("a wgpu-core view")
            .device()
            .get_queue()
            .expect("the device's queue"),
    );
    let from_encoder = wgpu::Queue::from_core(
        encoder
            .as_core()
            .expect("a wgpu-core encoder")
            .device()
            .get_queue()
            .expect("the device's queue"),
    );
    for queue in [from_view, from_encoder] {
        let core = queue.as_core().expect("a wgpu-core queue");
        assert!(Arc::ptr_eq(&core, &expected), "the engine's own queue");
    }
}

/// Hooks with no way to `unsafe`: everything they do goes through `ext`.
mod restricted {
    #![forbid(unsafe_code)]

    use engine_render::ext::{
        self, BindEntry, ColorAttachment, ComputePipelineDesc, RenderPassDesc, RenderPipelineDesc,
    };
    use engine_render::{
        ComputeTask, FrameContext, FrameHooks, FullscreenPass, FullscreenPassDesc, RenderError,
        wgpu,
    };

    /// Copies a staged colour into a second buffer.
    pub const COPY_WGSL: &str = "
@group(0) @binding(0) var<storage, read> source: vec4<f32>;
@group(0) @binding(1) var<storage, read_write> destination: vec4<f32>;

@compute @workgroup_size(1)
fn copy() {
    destination = source;
}
";

    /// Red from the scene colour, green and blue from the computed buffer.
    pub const POST_WGSL: &str = "
@group(0) @binding(0) var scene_color: texture_2d<f32>;
@group(0) @binding(1) var scene_sampler: sampler;
@group(0) @binding(2) var<storage, read> tint: vec4<f32>;

@fragment
fn fs_main(v: FullscreenVertex) -> @location(0) vec4<f32> {
    let c = textureSample(scene_color, scene_sampler, v.uv);
    return fullscreen_output(vec4<f32>(c.r, tint.g, tint.b, 1.0));
}
";

    /// A blue fullscreen triangle (no vertex buffer).
    pub const BLUE_WGSL: &str = "
@vertex
fn vs(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32((index << 1u) & 2u), f32(index & 2u));
    return vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fs() -> @location(0) vec4<f32> {
    return vec4<f32>(0.0, 0.0, 1.0, 1.0);
}

@group(0) @binding(0) var<storage, read_write> data: vec4<f32>;

@compute @workgroup_size(1)
fn fill() {
    data = vec4<f32>(1.0);
}
";

    /// A storage buffer of one `vec4<f32>` that copies and staging can
    /// write.
    fn vec4_buffer(gpu: ext::Gpu<'_>, label: &str) -> ext::Buffer {
        gpu.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    }

    /// The blue pipeline for `format`.
    fn blue_pipeline(gpu: ext::Gpu<'_>, format: wgpu::TextureFormat) -> ext::RenderPipeline {
        let module = gpu.create_shader("blue", BLUE_WGSL).expect("valid WGSL");
        gpu.create_render_pipeline(&RenderPipelineDesc {
            label: Some("blue"),
            layouts: None,
            vertex: (&module, "vs"),
            fragment: Some((&module, "fs")),
            vertex_buffers: &[],
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
        })
        .expect("pipeline")
    }

    /// Draws the blue triangle into the top-left `size`² corner of the
    /// output.
    fn blue_corner(ctx: &mut FrameContext<'_>, pipeline: &ext::RenderPipeline, size: u32) {
        let mut pass = ctx.encoder.render_pass(&RenderPassDesc {
            label: Some("blue corner"),
            color: &[Some(ColorAttachment {
                view: ctx.output_view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_scissor_rect(0, 0, size, size);
        pass.draw(0..3, 0..1);
    }

    /// Stages green into one buffer, copies it into another with a compute
    /// task, then post-processes the scene colour with it and draws a blue
    /// corner with its own pipeline.
    #[derive(Default)]
    pub struct Restricted {
        source: Option<ext::Buffer>,
        tint: Option<ext::Buffer>,
        copy: Option<ComputeTask>,
        post: Option<FullscreenPass>,
        sampler: Option<ext::Sampler>,
        blue: Option<ext::RenderPipeline>,
        pub frames: u32,
    }

    impl FrameHooks for Restricted {
        fn intermediate_format(&self) -> Option<wgpu::TextureFormat> {
            Some(wgpu::TextureFormat::Rgba8Unorm)
        }

        fn before_main_pass(&mut self, ctx: &mut FrameContext<'_>) {
            let source = self
                .source
                .get_or_insert_with(|| vec4_buffer(ctx.gpu, "source"));
            let tint = self
                .tint
                .get_or_insert_with(|| vec4_buffer(ctx.gpu, "tint"));
            let green: [f32; 4] = [0.0, 1.0, 0.0, 1.0];
            ctx.uploads
                .stage_buffer(&*source, 0, bytemuck::cast_slice(&green))
                .expect("staged");
            let copy = self.copy.get_or_insert_with(|| {
                ComputeTask::new(ctx.gpu, "copy", COPY_WGSL, "copy", None).expect("task")
            });
            let group = ctx
                .gpu
                .create_bind_group(
                    Some("copy"),
                    &copy.bind_group_layout(0),
                    &[BindEntry::buffer(0, &*source), BindEntry::buffer(1, &*tint)],
                )
                .expect("bind group");
            copy.dispatch(&mut ctx.encoder, &[(&group).into()], [1, 1, 1]);
        }

        fn after_main_pass(&mut self, ctx: &mut FrameContext<'_>) {
            self.frames += 1;
            let post = self.post.get_or_insert_with(|| {
                FullscreenPass::new(
                    ctx.gpu,
                    &FullscreenPassDesc {
                        label: "post",
                        fragment_wgsl: POST_WGSL,
                        fragment_entry: None,
                        format: ctx.output_format,
                        blend: None,
                        bind_group_layouts: None,
                    },
                )
                .expect("pass")
            });
            let sampler = self
                .sampler
                .get_or_insert_with(|| ctx.gpu.create_sampler(&Default::default()));
            let tint = self.tint.as_ref().expect("made before the main pass");
            let group = post
                .bind_group(ctx.scene_color_generation, |post| {
                    ctx.gpu.create_bind_group(
                        Some("post"),
                        &post.bind_group_layout(0).expect("group 0"),
                        &[
                            BindEntry::texture_view(0, ctx.scene_color),
                            BindEntry::sampler(1, sampler),
                            BindEntry::buffer(2, tint),
                        ],
                    )
                })
                .expect("bind group");
            post.draw_to_output(ctx, &[(&group).into()], None)
                .expect("draw");
            let blue = self
                .blue
                .get_or_insert_with(|| blue_pipeline(ctx.gpu, ctx.output_format));
            blue_corner(ctx, blue, 8);
            assert!(ctx.encoder.take_error().is_none());
            assert!(ctx.uploads.take_error().is_none());
        }
    }

    /// GPU resources a [`Stale`] hook keeps.
    pub struct Kept {
        buffer: ext::Buffer,
        layout: ext::BindGroupLayout,
        group: ext::BindGroup,
        fill: ext::ComputePipeline,
        task: ComputeTask,
        blue: ext::RenderPipeline,
    }

    /// Makes resources once and keeps using them, whatever the device
    /// generation (until `kept` is cleared): through a bind group, two
    /// pipelines, a buffer, a compute task, staging and a new bind group.
    #[derive(Default)]
    pub struct Stale {
        pub kept: Option<Kept>,
        pub kept_generation: Option<u64>,
        pub stage: Vec<Result<(), RenderError>>,
        pub create: Vec<Result<(), RenderError>>,
        pub generations: Vec<u64>,
    }

    impl FrameHooks for Stale {
        fn after_main_pass(&mut self, ctx: &mut FrameContext<'_>) {
            self.generations.push(ctx.gpu.generation());
            let kept = self.kept.get_or_insert_with(|| {
                let gpu = ctx.gpu;
                // One explicit layout, shared by the pipeline and the task.
                let layout = gpu.create_bind_group_layout(
                    Some("kept"),
                    &[wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    }],
                );
                let layouts = [(&layout).into()];
                let module = gpu.create_shader("fill", BLUE_WGSL).expect("valid WGSL");
                let fill = gpu
                    .create_compute_pipeline(&ComputePipelineDesc {
                        label: Some("fill"),
                        layouts: Some(&layouts),
                        module: &module,
                        entry_point: "fill",
                    })
                    .expect("compute pipeline");
                let task =
                    ComputeTask::new(gpu, "fill", BLUE_WGSL, "fill", Some(&layouts)).expect("task");
                let buffer = vec4_buffer(gpu, "kept");
                let group = gpu
                    .create_bind_group(Some("kept"), &layout, &[BindEntry::buffer(0, &buffer)])
                    .expect("bind group");
                Kept {
                    task,
                    blue: blue_pipeline(gpu, ctx.output_format),
                    buffer,
                    layout,
                    group,
                    fill,
                }
            });
            self.kept_generation.get_or_insert(kept.buffer.generation());
            // Staging.
            self.stage
                .push(ctx.uploads.stage_buffer(&kept.buffer, 0, &[0; 16]));
            // A pipeline and a bind group in a compute pass.
            let mut pass = ctx.encoder.compute_pass(Some("kept"));
            pass.set_pipeline(&kept.fill);
            pass.set_bind_group(0, &kept.group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
            drop(pass);
            // A buffer.
            ctx.encoder.clear_buffer(&kept.buffer, 0, None);
            // A compute task.
            kept.task
                .dispatch(&mut ctx.encoder, &[(&kept.group).into()], [1, 1, 1]);
            // A render pipeline (the pass's attachment is the engine's).
            blue_corner(ctx, &kept.blue, 8);
            // A layout and a buffer in a new bind group.
            self.create.push(
                ctx.gpu
                    .create_bind_group(None, &kept.layout, &[BindEntry::buffer(0, &kept.buffer)])
                    .map(drop),
            );
        }
    }
}

fn red_quad_scene(engine: &mut Engine) {
    let scene = engine.scene_mut();
    scene.set_camera(ortho_camera());
    scene.set_clear_color(Color::BLACK);
    let mesh = scene
        .add_mesh(primitives::quad(Vec2::splat(1.0)))
        .expect("mesh");
    let material = scene
        .add_material(Material::unlit(Color::RED))
        .expect("material");
    scene.add_node(Node::new(mesh, material));
}

fn target(engine: &Engine) -> OffscreenTarget {
    OffscreenTarget::new(
        engine.device(),
        SIZE,
        SIZE,
        wgpu::TextureFormat::Rgba8UnormSrgb,
    )
    .expect("target")
}

fn read(engine: &Engine, target: &OffscreenTarget) -> ImageData {
    target
        .read_pixels(engine.device(), engine.queue())
        .expect("readback")
}

#[test]
fn a_restricted_hook_draws_computes_and_stages() {
    let Some(mut engine) = engine(SIZE, SIZE) else {
        return;
    };
    red_quad_scene(&mut engine);
    engine.set_hooks(Box::new(restricted::Restricted::default()));
    let target = target(&engine);
    for frame in 0..2 {
        engine.render_to(&target).expect("render");
        let image = read(&engine, &target);
        save_png("extension_restricted", &image);
        // Red from the scene colour, green staged and copied by compute.
        assert_px(&image, 16, 16, [255, 255, 0], 2);
        assert_px(&image, 28, 28, [0, 255, 0], 2);
        // The hook's own pipeline, scissored to the corner.
        assert_px(&image, 2, 2, [0, 0, 255], 2);
        assert!(engine.take_errors().is_empty(), "frame {frame}");
    }
    let hooks = engine.hooks::<restricted::Restricted>().expect("hooks");
    assert_eq!(hooks.frames, 2);
    assert!(engine.context().errors().take().is_empty());
}

#[test]
fn a_stale_handle_is_refused_not_fatal() {
    let Some(mut engine) = engine(SIZE, SIZE) else {
        return;
    };
    let scene = engine.scene_mut();
    scene.set_camera(ortho_camera());
    scene.set_clear_color(Color::RED);
    engine.set_hooks(Box::new(restricted::Stale::default()));

    // On their own device, the kept resources work.
    let before = target(&engine);
    engine.render_to(&before).expect("render");
    assert!(engine.take_errors().is_empty());
    assert_px(&read(&engine, &before), 2, 2, [0, 0, 255], 2);
    let hooks = engine.hooks::<restricted::Stale>().expect("hooks");
    assert!(hooks.stage[0].is_ok() && hooks.create[0].is_ok());
    let first = hooks.generations[0];
    assert_eq!(hooks.kept_generation, Some(first));
    assert_eq!(
        engine.gpu().generation(),
        first,
        "owners see the hooks' generation"
    );

    // A new device: the hook keeps using the old device's resources.
    engine.recover_device().expect("recover");
    let recovered = engine.gpu().generation();
    assert_ne!(recovered, first);
    let after = target(&engine);
    let stats = engine
        .render_to(&after)
        .expect("the frame is still produced");
    assert_eq!(stats.nodes_drawn, 0);
    let hooks = engine.hooks::<restricted::Stale>().expect("hooks");
    assert_eq!(hooks.generations[1], recovered);
    assert!(
        matches!(&hooks.stage[1], Err(RenderError::Extension(m)) if m.contains("staged buffer")),
        "{:?}",
        hooks.stage[1]
    );
    assert!(
        matches!(&hooks.create[1], Err(RenderError::Extension(m)) if m.contains("layout")),
        "{:?}",
        hooks.create[1]
    );
    let errors = engine.take_errors();
    assert!(
        errors
            .iter()
            .all(|e| matches!(e, RenderError::Extension(_))),
        "{errors:?}"
    );
    // The recorder's refusals (compute pipeline, buffer, task, render
    // pipeline) and the staging refusal, one error each.
    let messages: Vec<String> = errors.iter().map(ToString::to_string).collect();
    assert_eq!(messages.len(), 2, "{messages:?}");
    assert!(
        messages[0].contains("compute pipeline") && messages[0].contains("and 3 more"),
        "{messages:?}"
    );
    assert!(messages[1].contains("staged buffer"), "{messages:?}");
    assert!(
        engine.context().errors().take().is_empty(),
        "nothing reached the device"
    );
    // Nothing of the hook was recorded: no blue corner.
    assert_px(&read(&engine, &after), 2, 2, [255, 0, 0], 2);

    // Re-created on the new device, they work again.
    engine.hooks_mut::<restricted::Stale>().expect("hooks").kept = None;
    engine.render_to(&after).expect("render");
    assert!(engine.take_errors().is_empty());
    assert_px(&read(&engine, &after), 2, 2, [0, 0, 255], 2);
    assert!(engine.context().errors().take().is_empty());
}

/// Uses the trusted opt-in: raw wgpu in `after_main_pass` and in a stage.
#[derive(Default)]
struct Trusted {
    stages: FrameStages,
    buffer: Option<BufferHandle>,
    saw_buffer: bool,
}

fn clear_output(encoder: &mut wgpu::CommandEncoder, view: &wgpu::TextureView, color: wgpu::Color) {
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("trusted clear"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(color),
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
}

impl FrameHooks for Trusted {
    fn stages(&mut self) -> FrameStages {
        self.stages
    }

    fn after_main_pass(&mut self, ctx: &mut FrameContext<'_>) {
        let buffer = self.buffer;
        // SAFETY: only encodes and stages, keeps nothing.
        let frame = unsafe { ctx.trusted() };
        clear_output(frame.encoder, frame.output_view, wgpu::Color::BLUE);
        if let Some(raw) = buffer.and_then(|h| frame.storage_buffer(h)) {
            frame
                .uploads
                .stage_buffer(raw, 0, &[0; 16])
                .expect("staged");
            self.saw_buffer = true;
        }
    }

    fn encode_stage(
        &mut self,
        stage: FrameStage,
        ctx: &mut FrameContext<'_>,
    ) -> Result<(), String> {
        // SAFETY: only encodes, keeps nothing.
        let frame = unsafe { ctx.trusted() };
        if stage == FrameStage::AfterFrame {
            clear_output(frame.encoder, frame.output_view, wgpu::Color::WHITE);
        }
        Ok(())
    }
}

#[test]
fn a_trusted_hook_still_reaches_wgpu() {
    let Some(mut engine) = engine(SIZE, SIZE) else {
        return;
    };
    red_quad_scene(&mut engine);
    let buffer = engine.scene_mut().add_buffer(vec![0; 16]);
    engine.set_hooks(Box::new(Trusted {
        buffer: Some(buffer),
        ..Trusted::default()
    }));
    let target = target(&engine);
    engine.render_to(&target).expect("render");
    assert_px(&read(&engine, &target), 16, 16, [0, 0, 255], 1);
    assert!(engine.hooks::<Trusted>().expect("hooks").saw_buffer);

    // A stage of its own command buffer, after the frame.
    engine.hooks_mut::<Trusted>().expect("hooks").stages =
        FrameStages::NONE.with(FrameStage::AfterFrame);
    engine.render_to(&target).expect("render");
    assert_px(&read(&engine, &target), 16, 16, [255, 255, 255], 1);
    assert!(engine.take_errors().is_empty());
    assert!(engine.context().errors().take().is_empty());
}

/// What the queue or an encoder would reject is refused before it reaches
/// wgpu, and kept for `take_error`: a misaligned staged buffer write (kept,
/// though returned as `Unaligned`), a compressed texture write that is not
/// block-aligned (when the adapter has a compressed format), and buffer
/// copies and clears out of range, unaligned, onto themselves or without
/// the usage. A legal empty vertex range keeps the pass recording. Nothing
/// reaches the device as an error.
#[test]
fn refused_writes_and_commands_never_reach_wgpu() {
    let Some(probe) = context() else { return };
    let offered = probe.adapter().features();
    drop(probe);
    let compressed = [
        (
            wgpu::Features::TEXTURE_COMPRESSION_BC,
            wgpu::TextureFormat::Bc1RgbaUnorm,
        ),
        (
            wgpu::Features::TEXTURE_COMPRESSION_ETC2,
            wgpu::TextureFormat::Etc2Rgb8Unorm,
        ),
        (
            wgpu::Features::TEXTURE_COMPRESSION_ASTC,
            wgpu::TextureFormat::Astc {
                block: wgpu::AstcBlock::B4x4,
                channel: wgpu::AstcChannel::Unorm,
            },
        ),
    ]
    .into_iter()
    .find(|(feature, _)| offered.contains(*feature));
    let config = GpuConfig {
        required_features: compressed.map_or(wgpu::Features::empty(), |(feature, _)| feature),
        ..GpuConfig::default()
    };
    let context = GpuContext::new_headless(&config).expect("the probed adapter");
    let device = context.device();
    let generation = engine_render::ext::next_generation();
    let gpu = engine_render::ext::Gpu::new(device, generation);
    let buffer = |usage: wgpu::BufferUsages| {
        gpu.create_buffer(&wgpu::BufferDescriptor {
            label: Some("refusals"),
            size: 16,
            usage,
            mapped_at_creation: false,
        })
    };
    let copy = wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
    let (a, b) = (buffer(copy), buffer(copy));
    let uniform = buffer(wgpu::BufferUsages::UNIFORM);
    let vertices = buffer(wgpu::BufferUsages::VERTEX);

    // Staging.
    let mut uploads = UploadQueue::new();
    let mut staging = uploads.staging(generation);
    assert!(matches!(
        staging.stage_buffer(&a, 2, &[0; 4]),
        Err(RenderError::Unaligned { offset: 2, len: 4 })
    ));
    let kept = staging.take_error().expect("the misaligned write is kept");
    assert!(kept.to_string().contains("multiple of 4"), "{kept}");
    assert!(staging.stage_buffer(&a, 0, &[0; 16]).is_ok());
    if let Some((_, format)) = compressed {
        let texture = gpu.create_texture(&wgpu::TextureDescriptor {
            label: Some("compressed"),
            size: wgpu::Extent3d {
                width: 16,
                height: 16,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let block = format.block_copy_size(None).expect("copyable");
        let region = |x: u32, width: u32| engine_render::TextureRegion {
            mip_level: 0,
            x,
            y: 0,
            width,
            height: 8,
        };
        // 6 texels are a block and a half: wgpu rejects the width.
        for unaligned in [region(0, 6), region(2, 8)] {
            let refused = staging.stage_texture(&texture, unaligned, 2 * block, &[0; 64]);
            assert!(
                matches!(&refused, Err(RenderError::Extension(m)) if m.contains("aligned")),
                "{format:?} {unaligned:?}: {refused:?}"
            );
        }
        assert!(staging.take_error().is_some());
        staging
            .stage_texture(&texture, region(8, 8), 2 * block, &[0; 64])
            .expect("a block-aligned write");
    }
    assert!(staging.take_error().is_none());
    uploads.flush(context.queue());

    // Recording.
    let target = gpu.create_texture(&wgpu::TextureDescriptor {
        label: Some("refusals target"),
        size: wgpu::Extent3d {
            width: 4,
            height: 4,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = target.create_view(&Default::default());
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut recorder = engine_render::ext::Recorder::new(&mut encoder, generation);
        recorder.copy_buffer_to_buffer(&a, 0, &a, 8, 4);
        recorder.copy_buffer_to_buffer(&a, 0, &b, 2, 4);
        recorder.copy_buffer_to_buffer(&a, 0, &b, 0, 6);
        recorder.copy_buffer_to_buffer(&a, 8, &b, 0, 16);
        recorder.copy_buffer_to_buffer(&uniform, 0, &b, 0, 4);
        recorder.copy_buffer_to_buffer(&a, 0, &uniform, 0, 4);
        recorder.clear_buffer(&b, 2, None);
        recorder.clear_buffer(&b, 0, Some(6));
        recorder.clear_buffer(&b, 8, Some(16));
        recorder.clear_buffer(&b, 20, None);
        recorder.clear_buffer(&uniform, 0, None);
        let refused = recorder.take_error().expect("refused");
        assert!(
            refused.to_string().contains("and 10 more"),
            "every one refused: {refused}"
        );
        // Legal, also when empty.
        recorder.copy_buffer_to_buffer(&a, 0, &b, 0, 16);
        recorder.copy_buffer_to_buffer(&a, 16, &b, 16, 0);
        recorder.clear_buffer(&b, 8, None);
        recorder.clear_buffer(&b, 16, None);
        let color = [Some(engine_render::ext::ColorAttachment {
            view: (&view).into(),
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                store: wgpu::StoreOp::Store,
            },
        })];
        let desc = engine_render::ext::RenderPassDesc {
            label: Some("refusals"),
            color: &color,
            depth_stencil: None,
        };
        {
            let mut pass = recorder.render_pass(&desc);
            // An empty mesh: wgpu binds an empty range.
            pass.set_vertex_buffer(0, &vertices, 16..16);
            pass.set_vertex_buffer(1, &vertices, 4..4);
            assert!(pass.is_recording(), "an empty range is legal");
        }
        assert!(recorder.take_error().is_none());
        for refused in 0..3 {
            let mut pass = recorder.render_pass(&desc);
            match refused {
                0 => pass.set_vertex_buffer(0, &uniform, ..),
                1 => pass.set_vertex_buffer(0, &vertices, 2..),
                _ => pass.set_index_buffer(&vertices, wgpu::IndexFormat::Uint32, ..),
            }
            assert!(!pass.is_recording(), "case {refused}");
        }
        let refused = recorder.take_error().expect("refused");
        assert!(refused.to_string().contains("and 2 more"), "{refused}");
    }
    context.queue().submit([encoder.finish()]);
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    assert_eq!(context.errors().take(), Vec::<String>::new());
}
