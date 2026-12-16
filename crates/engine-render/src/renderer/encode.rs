//! Frame encoding: the instance buffer, frame globals, the main pass over
//! the sorted draw list and the frame hooks around it.

use std::time::Instant;

use engine_core::color::linear_to_srgb;
use engine_core::{Color, Frustum};

use super::features::{self, FeatureInputs, FeatureStatus};
use super::light_tiles;
use super::mirrors::{Group2Bind, MeshMirror};
use super::occlusion::{self, List};
use super::oit;
use super::pipeline_cache::DrawStage;
use super::samples::SampleKey;
use super::shared::{create_buffer, instance_capacity};
use super::tone_map::BloomInput;
use super::{lights, shadows};
use super::{FeatureNeeds, RenderStats, Renderer, ToneMapping};
use crate::draw_list;
use crate::error::{RenderError, SceneError};
use crate::ext;
use crate::hooks::{FrameContext, FrameHooks, FrameStage};
use crate::pipeline::TargetKey;
use crate::scene::Scene;
use crate::scope;
use crate::target::{AttachmentKey, FrameTarget};
use crate::uniforms::{
    EnvironmentGlobals, FrameGlobals, FrameGlobalsInput, InstanceRecord, INSTANCE_STRIDE,
    MAX_LOCAL_LIGHTS, MAX_TILED_LIGHTS,
};
use crate::upload::UploadQueue;

/// Zeros for the part of an immediate data block a node does not cover.
static IMMEDIATE_ZEROS: [u8; crate::shader::MAX_IMMEDIATE_SIZE as usize] =
    [0; crate::shader::MAX_IMMEDIATE_SIZE as usize];

/// The result of [`Renderer::encode`]: an unsubmitted command buffer.
#[derive(Debug)]
pub struct EncodedFrame {
    /// The recorded commands. Flush the frame's [`UploadQueue`] first, then
    /// submit these.
    pub commands: wgpu::CommandBuffer,
    /// What was recorded.
    pub stats: RenderStats,
}

/// The result of [`Renderer::encode_frame`]: unsubmitted command buffers.
#[derive(Debug)]
pub struct EncodedFrames {
    /// The recorded commands, in order. Flush the frame's [`UploadQueue`]
    /// first, then submit all of them in one submit, in this order.
    pub commands: Vec<wgpu::CommandBuffer>,
    /// What was recorded.
    pub stats: RenderStats,
}

/// Whether the built-in shaders must apply the sRGB transfer function
/// themselves for a target of this format (8/10-bit UNORM colour formats
/// without an sRGB view).
pub fn needs_manual_srgb(format: wgpu::TextureFormat) -> bool {
    matches!(
        format,
        wgpu::TextureFormat::Rgba8Unorm
            | wgpu::TextureFormat::Bgra8Unorm
            | wgpu::TextureFormat::Rgb10a2Unorm
    )
}

fn clear_color(color: Color, encode: bool) -> wgpu::Color {
    let f = |c: f32| {
        if encode {
            f64::from(linear_to_srgb(c.clamp(0.0, 1.0)))
        } else {
            f64::from(c)
        }
    };
    wgpu::Color {
        r: f(color.r),
        g: f(color.g),
        b: f(color.b),
        a: f64::from(color.a),
    }
}

fn mul_color(a: Color, b: Color) -> Color {
    Color::new(a.r * b.r, a.g * b.g, a.b * b.b, a.a * b.a)
}

/// Finishes `encoder`, unless the commands it recorded fail validation: a
/// command buffer that does would make the whole submission invalid (and
/// reach the device's uncaptured-error handler), so the error is returned
/// instead.
fn finish(
    device: &wgpu::Device,
    encoder: wgpu::CommandEncoder,
) -> Result<wgpu::CommandBuffer, RenderError> {
    match scope::capture(device, || encoder.finish()) {
        (commands, None) => Ok(commands),
        (_, Some(message)) => Err(RenderError::Validation(message)),
    }
}

/// Draws `mesh`: `instances` of the bound instance buffer, or as the
/// indirect arguments at `indirect` say.
fn draw_mesh(
    pass: &mut wgpu::RenderPass<'_>,
    mesh: &MeshMirror,
    instances: std::ops::Range<u32>,
    indirect: Option<(&wgpu::Buffer, u64)>,
) {
    match (indirect, mesh.index.is_some()) {
        (Some((buffer, offset)), true) => pass.draw_indexed_indirect(buffer, offset),
        (Some((buffer, offset)), false) => pass.draw_indirect(buffer, offset),
        (None, true) => pass.draw_indexed(0..mesh.element_count, 0, instances),
        (None, false) => pass.draw(0..mesh.element_count, instances),
    }
}

impl Renderer {
    /// Not part of the API; for differential tests only. While enabled,
    /// every renderer encoding on the calling thread sorts the draw list
    /// with a plain comparison sort and writes one shadow instance record
    /// per caster and layer (the layouts before the compact sort and the
    /// shadow caster deduplication). Frames must look the same either way.
    #[doc(hidden)]
    pub fn set_reference_draw_streams(enabled: bool) {
        draw_list::set_reference(enabled);
    }

    /// Encodes one frame of `scene` into `target`.
    ///
    /// Resources that changed since the last call are (re)created and
    /// their bytes staged in `uploads`, together with the frame globals and
    /// instance data. `hooks` run before and after the main pass. Nothing
    /// is submitted: flush `uploads` with
    /// [`UploadQueue::flush`] and then submit
    /// [`EncodedFrame::commands`].
    ///
    /// Each frame's writes are a batch that must be resolved before the next
    /// `encode`, with this queue or any other: flushed
    /// ([`UploadQueue::flush`]), handed on to a later queue
    /// ([`UploadQueue::defer_into`]) or discarded ([`UploadQueue::discard`],
    /// or dropping the queue). Otherwise the next `encode` fails with
    /// [`RenderError::PendingUploads`]. If a frame is abandoned (or `encode`
    /// fails), discard its uploads: the next encode re-creates the resources
    /// whose writes were lost — and only those — so nothing references
    /// unwritten data. CPU copies the scene released after that upload
    /// ([`ResourceRetention::ReleaseAfterUpload`](crate::ResourceRetention))
    /// are given back to the scene for it and released again once uploaded.
    ///
    /// Nodes whose mesh, material, shader or pipeline is unavailable are
    /// skipped (counted in [`RenderStats::nodes_skipped`], details via
    /// [`Renderer::take_errors`]); the frame is still produced. That
    /// includes a material whose storage buffers are smaller than its
    /// shader's bindings need (see
    /// [`ShaderInfo::storage_bindings`](crate::shader::ShaderInfo::storage_bindings)).
    ///
    /// If the recorded commands fail validation anyway (a raw bind group
    /// that does not fit its shader or belongs to another device, or hooks
    /// that record invalid commands), no command buffer is returned:
    /// the result is [`RenderError::Validation`], and the frame must be
    /// abandoned like any failed encode. The materials with a raw bind group
    /// that the frame drew are reported
    /// ([`SceneError::InvalidMaterial`](crate::SceneError::InvalidMaterial))
    /// and skipped until they change, so the next frame draws the rest.
    ///
    /// `hooks` must record no [`FrameStage`]s ([`FrameHooks::stages`]):
    /// a frame with stages is several command buffers, which only
    /// [`Renderer::encode_frame`] returns ([`RenderError::Hook`] otherwise).
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        scene: &mut Scene,
        target: &FrameTarget<'_>,
        hooks: &mut dyn FrameHooks,
        uploads: &mut UploadQueue,
    ) -> Result<EncodedFrame, RenderError> {
        let frames = self.encode_frames(device, scene, target, hooks, uploads, false)?;
        let mut commands = frames.commands;
        match (commands.pop(), commands.is_empty()) {
            (Some(commands), true) => Ok(EncodedFrame {
                commands,
                stats: frames.stats,
            }),
            _ => Err(RenderError::Hook(
                "a frame of several command buffers".into(),
            )),
        }
    }

    /// Encodes one frame like [`Renderer::encode`], as an ordered list of
    /// command buffers: one, plus two for each stage that `hooks` record
    /// ([`FrameHooks::stages`]; the stage's own buffer and the frame's work
    /// after it, none after [`FrameStage::AfterFrame`]). Flush `uploads`,
    /// then submit every buffer, in order, in one submit.
    pub fn encode_frame(
        &mut self,
        device: &wgpu::Device,
        scene: &mut Scene,
        target: &FrameTarget<'_>,
        hooks: &mut dyn FrameHooks,
        uploads: &mut UploadQueue,
    ) -> Result<EncodedFrames, RenderError> {
        self.encode_frames(device, scene, target, hooks, uploads, true)
    }

    /// Records the frame; if its commands fail validation, nothing of it is
    /// returned, and the materials with a raw bind group it drew are
    /// skipped from then on until they change (wgpu cannot tell which draw
    /// was invalid; the renderer checks everything else it binds itself).
    fn encode_frames(
        &mut self,
        device: &wgpu::Device,
        scene: &mut Scene,
        target: &FrameTarget<'_>,
        hooks: &mut dyn FrameHooks,
        uploads: &mut UploadQueue,
        allow_stages: bool,
    ) -> Result<EncodedFrames, RenderError> {
        let frames = self.record_frames(device, scene, target, hooks, uploads, allow_stages);
        if let Err(RenderError::Validation(message)) = &frames {
            self.quarantine_raw_materials(message);
        }
        frames
    }

    /// Skips the materials with a raw bind group that this frame drew,
    /// reporting each once, after the frame failed validation with
    /// `message`.
    fn quarantine_raw_materials(&mut self, message: &str) {
        let mut quarantined: Vec<u32> = Vec::new();
        for draw in &self.draws {
            let index = draw.material;
            let Some(Some(material)) = self.mirrors.materials.get_mut(index as usize) else {
                continue;
            };
            let raw = material
                .gpu
                .as_ref()
                .is_some_and(|gpu| matches!(gpu.group2, Group2Bind::Raw(_)));
            if !raw {
                continue;
            }
            material.gpu = None;
            self.quarantine
                .push((index, material.generation, material.revision));
            quarantined.push(index);
        }
        for index in quarantined {
            self.record(RenderError::Scene(SceneError::InvalidMaterial(format!(
                "material {index}: its raw bind group was in a frame that failed validation \
                 (skipped until the material changes): {message}"
            ))));
        }
    }

    fn record_frames(
        &mut self,
        device: &wgpu::Device,
        scene: &mut Scene,
        target: &FrameTarget<'_>,
        hooks: &mut dyn FrameHooks,
        uploads: &mut UploadQueue,
        allow_stages: bool,
    ) -> Result<EncodedFrames, RenderError> {
        let max = device.limits().max_texture_dimension_2d;
        if target.width == 0 || target.height == 0 || target.width > max || target.height > max {
            return Err(RenderError::InvalidTarget(format!(
                "size {}x{} (allowed 1..={max})",
                target.width, target.height
            )));
        }
        let started = Instant::now();
        // What became of the earlier frames' uploads: a discarded batch is
        // rolled back, a pending one refuses this frame.
        self.resolve_batches(scene)?;
        if self.device.as_ref() != Some(device) {
            // A device given after `invalidate_device` keeps the generation
            // that call made (owners may have stamped resources with it);
            // replacing a device makes a new one.
            let released = self.device.is_none();
            let generation = self.device_generation;
            self.invalidate_device();
            if released {
                self.device_generation = generation;
            }
            self.device = Some(device.clone());
        }
        // Taken now, so a failed encode drops the request.
        let timestamp_destination = self.timestamp_destination.take();
        let capacities_before = (
            self.draws.capacity(),
            self.sort_scratch.capacities(),
            uploads.capacities(),
            self.shadow_scratch_capacities(),
        );
        let staged_before = uploads.pending_bytes();

        // From here on this frame's writes are a batch: if this encode fails
        // below and the caller discards them, the next encode rolls back.
        self.open_batch(uploads);
        self.ensure_core(device, uploads);
        self.sync_resources(device, scene, uploads);

        let hook_intermediate = hooks.intermediate_format();
        let ambient_occlusion = scene
            .ambient_occlusion()
            .copied()
            .filter(|o| o.intensity > 0.0);
        let scene_bloom = scene.bloom().copied().filter(|b| b.intensity > 0.0);
        // Which optional passes this frame runs, decided in one place: the
        // renderer reports the same value (`Renderer::effective_features`).
        let mut features = features::resolve(&FeatureInputs {
            settings: self.settings,
            ambient_occlusion_wanted: ambient_occlusion.is_some(),
            bloom_wanted: scene_bloom.is_some(),
            hook_intermediate: hook_intermediate.is_some(),
            occlusion_supported: occlusion::supported(device),
            tiles_supported: light_tiles::supported(device),
            oit_in_build: oit::in_build(),
            // Asked only when it matters: the adapter info allocates.
            oit_on_device: self.settings.order_independent_transparency
                && oit::in_build()
                && oit::on_device(device),
        });
        // Tone mapping is the renderer's only when the hooks leave the
        // output to it.
        let tone_mapping = if features.tone_mapping.is_effective() {
            self.settings.tone_mapping
        } else {
            ToneMapping::None
        };
        let intermediate = self.intermediate_format(hook_intermediate);
        let main_format = intermediate.unwrap_or(target.format);
        // Ambient occlusion reads the depth prepass's depth buffer.
        let occlusion = ambient_occlusion.filter(|_| features.ambient_occlusion.is_effective());
        // Occlusion culling tests against the prepass's depth.
        let culling = features.occlusion_culling.is_effective();
        // Tiled lighting bounds its tiles by the prepass's depth.
        let tiled = features.tiled_lighting.is_effective();
        let prepass_on = features.depth_prepass.is_effective();
        let mut transparency = features.order_independent_transparency.is_effective();
        let attachment_key = AttachmentKey {
            width: target.width,
            height: target.height,
            color: main_format,
            requested_samples: self.settings.sample_count,
            depth: self.settings.depth_format,
            // The depth prepass leaves its depth for the main pass (and
            // the occlusion pass), so the buffer cannot be memoryless then.
            depth_usage: if occlusion.is_some() || culling || tiled {
                wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING
            } else if prepass_on {
                wgpu::TextureUsages::RENDER_ATTACHMENT
            } else {
                crate::target::TRANSIENT
            },
            intermediate,
            oit: transparency,
        };
        let reallocated = self
            .attachments
            .ensure(device, attachment_key)
            .map_err(RenderError::InvalidTarget)?;
        self.resolved_samples = Some((
            SampleKey {
                color: main_format,
                depth: self.settings.depth_format,
                requested: self.settings.sample_count,
            },
            self.attachments.samples,
        ));
        // A new intermediate view, or the caller's view (which can be a
        // different one every frame), is a new scene colour.
        if reallocated || self.attachments.intermediate.is_none() {
            self.scene_color_generation += 1;
        }
        let scene_color_generation = self.scene_color_generation;
        let mut target_key = TargetKey {
            color: main_format,
            depth: self.settings.depth_format,
            samples: self.attachments.samples,
            oit: transparency,
        };
        // The blended draws that add to the transparency sums need the
        // composite to reach the target: without it (reported once, when
        // its creation fails) they are drawn sorted, as without the setting.
        let composite = if transparency {
            let mut errors = Vec::new();
            let pipeline = self
                .composite
                .pipeline(
                    device,
                    &target_key,
                    needs_manual_srgb(main_format),
                    &mut errors,
                )
                .cloned();
            for e in errors {
                if self.errors.len() < super::MAX_ERRORS {
                    self.errors.push(e);
                } else {
                    self.dropped_errors += 1;
                }
            }
            pipeline
        } else {
            None
        };
        if composite.is_none() && transparency {
            transparency = false;
            target_key.oit = false;
            features.order_independent_transparency = FeatureStatus::UnsupportedDevice;
        }

        let mut stats = RenderStats {
            sample_count: self.attachments.samples,
            ..RenderStats::default()
        };
        let aspect = target.width as f32 / target.height as f32;
        self.select_lods(scene);
        // Bloom needs the floating-point scene colour of tone mapping.
        let bloom = scene_bloom.filter(|_| features.bloom.is_effective());
        let needs = FeatureNeeds {
            tone_mapping: (tone_mapping != ToneMapping::None).then_some(target.format),
            bloom: bloom.is_some(),
            ambient_occlusion: occlusion.is_some(),
            occlusion_culling: culling,
            light_tiles: tiled,
        };
        // The passes this frame needs and does not have yet are created
        // while the draws are built.
        self.with_feature_passes(device, needs, |renderer| {
            renderer.build_draws(device, scene, target_key, aspect, prepass_on, &mut stats);
            draw_list::sort(&mut renderer.draws, &mut renderer.sort_scratch);
        })?;

        let shadow = self.prepare_shadows(device, scene, aspect, &mut stats);
        let camera = scene.camera();
        let frustum = self
            .settings
            .frustum_culling
            .then(|| Frustum::from_view_projection(&camera.view_projection(aspect)));
        let lights = lights::select(
            scene.lights.iter().map(|(_, _, light)| light),
            frustum.as_ref(),
            camera.position(),
            if tiled {
                MAX_TILED_LIGHTS
            } else {
                MAX_LOCAL_LIGHTS
            },
        );
        stats.local_lights = lights.records.len() as u32;
        stats.local_lights_dropped = lights.dropped;
        // Shadows stay with the nearest lights, those of `FrameGlobals`.
        let nearest = &lights.lights[..lights.lights.len().min(MAX_LOCAL_LIGHTS)];
        let local_shadow = self.prepare_local_shadows(device, scene, nearest, &mut stats);
        let bake = self.prepare_environment(device, scene, uploads, &mut stats);
        let environment = scene
            .environment()
            .zip(self.environment.as_ref())
            .map(|(e, baked)| (*e, baked));
        let environment_globals = environment.map(|(e, baked)| EnvironmentGlobals {
            intensity: e.intensity,
            max_specular_lod: baked.max_specular_lod(),
            sh: baked.sh,
        });
        let sky = match (environment, self.ibl.as_mut()) {
            (Some((e, baked)), Some(ibl)) if e.skybox => Some(ibl.sky(device, &target_key, baked)),
            _ => None,
        };

        let Some(core) = self.core.as_mut() else {
            return Err(RenderError::InvalidTarget(
                "renderer core missing".to_owned(),
            ));
        };

        // Instance data: the main pass's in sorted draw order, then the
        // shadow casters' and the local shadow casters', each caster once
        // however many layers draw it (`shadows::plan_runs`).
        let total_instances: u64 = self.draws.iter().map(|d| u64::from(d.instances)).sum();
        let main_instance_bytes = total_instances * INSTANCE_STRIDE;
        let instances_of = |draws: &[shadows::ShadowDraw]| -> u64 {
            draws.iter().map(|d| u64::from(d.instances)).sum()
        };
        let shadow_instance_bytes =
            main_instance_bytes + instances_of(&self.shadow_draws) * INSTANCE_STRIDE;
        let instance_bytes =
            shadow_instance_bytes + instances_of(&self.local_shadow_draws) * INSTANCE_STRIDE;
        if instance_bytes > core.instance_capacity {
            let capacity = instance_capacity(
                instance_bytes,
                core.instance_capacity,
                device.limits().max_buffer_size,
            )?;
            core.instances = create_buffer(
                device,
                "engine instances",
                capacity,
                // Occlusion culling reads the records in a compute pass.
                wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::STORAGE,
            );
            core.instance_capacity = capacity;
        }
        let draws = self
            .draws
            .iter()
            .map(|d| d.node)
            .chain(self.shadow_draws.iter().map(|d| d.node))
            .chain(self.local_shadow_draws.iter().map(|d| d.node));
        let nodes = &scene.nodes;
        uploads.stage_buffer_with(&core.instances, 0, instance_bytes as usize, |dst| {
            let mut offset = 0;
            let mut write = |record: InstanceRecord| {
                dst[offset..offset + INSTANCE_STRIDE as usize]
                    .copy_from_slice(bytemuck::bytes_of(&record));
                offset += INSTANCE_STRIDE as usize;
            };
            for node in draws {
                let Some(node) = nodes.get_by_index(node) else {
                    continue;
                };
                match &node.instances {
                    None => write(InstanceRecord::new(&node.transform, node.tint)),
                    Some(instances) => {
                        for instance in instances {
                            write(InstanceRecord::new(
                                &(node.transform * instance.transform),
                                mul_color(node.tint, instance.tint),
                            ));
                        }
                    }
                }
            }
        })?;

        // Occlusion culling: which batches the GPU tests.
        let batches: Vec<draw_list::Batch> = draw_list::batches(&self.draws).collect();
        let cull_plan = match (culling, self.occlusion.as_mut()) {
            (true, Some(culler)) => {
                let mirrors = &self.mirrors;
                let meshes = &scene.meshes;
                culler.prepare(
                    device,
                    uploads,
                    &batches,
                    |mesh| {
                        let bounds = meshes.get_by_index(mesh)?.info.bounds;
                        let elements = mirrors.meshes.get(mesh as usize)?.as_ref()?.element_count;
                        Some((bounds, elements))
                    },
                    &core.instances,
                    total_instances as u32,
                    scene.camera().view_projection(aspect),
                    (target.width, target.height),
                )?
            }
            _ => None,
        };
        if let Some(plan) = &cull_plan {
            stats.occlusion_culled_draws = plan.slots.iter().flatten().count() as u32;
            stats.occlusion_tested_instances = plan.tested;
        }

        let encode_srgb = needs_manual_srgb(main_format);
        let globals = FrameGlobals::new(&FrameGlobalsInput {
            camera: scene.camera(),
            ambient: scene.ambient(),
            directional: scene.directional(),
            width: target.width,
            height: target.height,
            time_seconds: self.time_seconds,
            encode_srgb,
            frame_index: self.frame_index,
            local_lights: &lights.records,
            shadow: shadow
                .as_ref()
                .map(|(cascades, size)| cascades.globals(scene.shadows(), *size)),
            environment: environment_globals,
            local_shadow: local_shadow.as_ref().map(|p| &p.globals),
            ambient_occlusion: occlusion.is_some(),
            tiled_lights: tiled.then(|| {
                let (x, _) = light_tiles::tile_counts((target.width, target.height));
                (lights.records.len() as u32, x)
            }),
        });
        uploads.stage_buffer(&core.frame_buffer, 0, bytemuck::bytes_of(&globals))?;

        let stages = hooks.stages();
        if !allow_stages && !stages.is_empty() {
            return Err(RenderError::Hook(
                "hooks record stages: use Renderer::encode_frame".into(),
            ));
        }
        let new_encoder = |label| {
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) })
        };
        let mut commands = Vec::with_capacity(1 + 2 * stages.bits().count_ones() as usize);
        // The environment bake, if any, comes first in the frame's encoder.
        let mut encoder = bake.unwrap_or_else(|| new_encoder("engine frame"));
        let scene_color = self
            .attachments
            .intermediate
            .as_ref()
            .unwrap_or(target.color_view);
        let core = &*core;
        let time_seconds = self.time_seconds;
        let frame_index = self.frame_index;
        let mirrors = &self.mirrors;
        let generation = self.device_generation;
        let (errors, dropped_errors) = (&mut self.errors, &mut self.dropped_errors);
        // Runs a hook with a restricted context over `$encoder`, then
        // records what the context refused and the hook did not take.
        macro_rules! with_context {
            ($encoder:expr, |$ctx:ident| $call:expr) => {{
                let mut $ctx = FrameContext {
                    gpu: ext::Gpu::new(device, generation),
                    encoder: ext::Recorder::new($encoder, generation),
                    uploads: uploads.staging(generation),
                    output_view: ext::TextureViewRef::new(target.color_view, generation),
                    output_format: target.format,
                    width: target.width,
                    height: target.height,
                    scene_color: ext::TextureViewRef::new(scene_color, generation),
                    scene_color_format: main_format,
                    scene_color_generation,
                    frame_globals: ext::BindGroupRef::new(&core.frame_group, generation),
                    frame_globals_layout: ext::BindGroupLayoutRef::new(
                        &core.frame_layout,
                        generation,
                    ),
                    scene,
                    time_seconds,
                    frame_index,
                    mirrors,
                };
                let result = $call;
                for refused in $ctx.take_refusals().into_iter().flatten() {
                    super::record_into(errors, dropped_errors, refused);
                }
                result
            }};
        }
        // Ends the frame's buffer so far and records the stage into a buffer
        // of its own. The frame's encoder is created lazily by wgpu: one
        // that records nothing more is dropped without a command buffer.
        macro_rules! stage {
            ($stage:expr) => {
                if stages.contains($stage) {
                    let before = std::mem::replace(&mut encoder, new_encoder("engine frame"));
                    commands.push(finish(device, before)?);
                    let mut own = new_encoder("engine frame stage");
                    with_context!(&mut own, |ctx| hooks.encode_stage($stage, &mut ctx))
                        .map_err(RenderError::Hook)?;
                    commands.push(finish(device, own)?);
                }
            };
        }
        with_context!(&mut encoder, |ctx| hooks.before_main_pass(&mut ctx));
        stage!(FrameStage::BeforeMainPass);

        let shadow_map = match (&shadow, &self.shadow_map) {
            (Some((cascades, _)), Some(map)) => {
                let view_proj = cascades.fits.map(|fit| fit.view_proj);
                stats.shadow_draw_calls = map.encode(
                    &mut encoder,
                    uploads,
                    &view_proj[..cascades.count],
                    &self.mirrors,
                    &core.instances,
                    main_instance_bytes..shadow_instance_bytes,
                )?;
                Some(map)
            }
            _ => None,
        };
        let local_shadow_map = match (&local_shadow, &self.local_shadow_map) {
            (Some(plan), Some(map)) => {
                stats.local_shadow_draw_calls = map.encode(
                    &mut encoder,
                    uploads,
                    &plan.view_proj,
                    &self.mirrors,
                    &core.instances,
                    shadow_instance_bytes..instance_bytes,
                )?;
                Some(map)
            }
            _ => None,
        };
        let occlusion_target = match (occlusion, self.ssao.as_mut()) {
            (Some(_), Some(ssao)) => Some(ssao.prepare(device, (target.width, target.height))),
            _ => None,
        };
        let tiles = match self.light_tiles.as_mut().filter(|_| tiled) {
            Some(culler) => {
                culler.stage_lights(uploads, &lights.records)?;
                let id = culler.prepare(device, (target.width, target.height));
                stats.light_tiles = {
                    let (x, y) = light_tiles::tile_counts((target.width, target.height));
                    x * y
                };
                Some(id)
            }
            None => None,
        };
        // What `@group(3)` binds: ambient occlusion, light tiles, shadow
        // map, environment, local shadow map (0 for placeholders).
        let ids = [
            occlusion_target.as_ref().map_or(0, |t| t.id),
            tiles.unwrap_or(0),
            shadow_map.map_or(0, |m| m.id),
            self.environment
                .as_ref()
                .filter(|_| environment.is_some())
                .map_or(0, |e| e.id),
            local_shadow_map.map_or(0, |m| m.id),
        ];
        if self.group3.as_ref().is_none_or(|(k, _)| *k != ids) {
            let (cube, flat) = &core.environment_placeholders;
            let baked = self.environment.as_ref().filter(|_| ids[3] != 0);
            let group = shadows::group3(
                device,
                &core.shadow_layout,
                &shadows::Group3Views {
                    shadow: shadow_map.map_or(&core.shadow_placeholder, |m| &m.view),
                    local_shadow: local_shadow_map.map_or(&core.shadow_placeholder, |m| &m.view),
                    shadow_sampler: &core.shadow_sampler,
                    specular: baked.map_or(cube, |b| &b.specular_view),
                    brdf: match (baked, self.ibl.as_ref()) {
                        (Some(_), Some(ibl)) => &ibl.lut_view,
                        _ => flat,
                    },
                    sampler: &core.environment_sampler,
                    ambient_occlusion: occlusion_target.as_ref().map_or(flat, |t| t.view),
                    light_tiles: match (tiles, self.light_tiles.as_ref()) {
                        (Some(_), Some(culler)) => {
                            culler.view().unwrap_or(&core.light_tiles_placeholder)
                        }
                        _ => &core.light_tiles_placeholder,
                    },
                    tiled_lights: match (tiles, self.light_tiles.as_ref()) {
                        (Some(_), Some(culler)) => &culler.lights,
                        _ => &core.tiled_lights_placeholder,
                    },
                },
            );
            self.group3 = Some((ids, group));
        }
        let shadow_group = self.group3.as_ref().map(|(_, g)| g);

        // The depth prepass: the opaque draws that take part write the
        // depth buffer first, so the main pass shades only the surface in
        // front at each pixel. Instance ranges are the main pass's.
        let prepass = self
            .attachments
            .depth
            .as_ref()
            .filter(|_| occlusion.is_some() || self.draws.iter().any(|d| d.prepass.is_some()));
        if let Some(depth) = prepass {
            // With occlusion culling the prepass has two phases: the culled
            // batches' instances visible in the previous frame, then (after
            // the depth pyramid and the second cull pass) those that became
            // visible. Other batches are drawn whole in the first phase.
            let phases: &[List] = if cull_plan.is_some() {
                &[List::FirstPhase, List::SecondPhase]
            } else {
                &[List::FirstPhase]
            };
            for &phase in phases {
                let culler = self.occlusion.as_mut();
                match (phase, &cull_plan, culler) {
                    (List::FirstPhase, Some(plan), Some(culler)) => {
                        culler.encode_first(&mut encoder, plan);
                    }
                    (List::SecondPhase, Some(plan), Some(culler)) => {
                        if let Some(depth) = self.attachments.depth_sampled.as_ref() {
                            culler.encode_second(
                                device,
                                &mut encoder,
                                plan,
                                depth,
                                self.attachments.samples,
                                self.attachments.generation,
                            );
                        }
                    }
                    _ => {}
                }
                let first = phase == List::FirstPhase;
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("engine depth prepass"),
                    color_attachments: &[],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: depth,
                        depth_ops: Some(wgpu::Operations {
                            load: if first {
                                wgpu::LoadOp::Clear(1.0)
                            } else {
                                wgpu::LoadOp::Load
                            },
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: timestamp_destination
                        .as_ref()
                        .filter(|_| first)
                        .map(|d| d.pass_writes(true, false)),
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_bind_group(0, Some(&core.frame_group), &[]);
                pass.set_bind_group(3, shadow_group, &[]);
                let mut direct_bound = false;
                let mut current_pipeline = u32::MAX;
                let mut current_material = u32::MAX;
                let mut current_mesh = u32::MAX;
                for (position, batch) in batches.iter().enumerate() {
                    let Some(prepass_pipeline) = batch.prepass else {
                        continue;
                    };
                    let culled = cull_plan
                        .as_ref()
                        .and_then(|plan| plan.slots[position].map(|slot| (plan, slot)))
                        .zip(self.occlusion.as_ref());
                    // The second phase draws only the culled batches.
                    if !first && culled.is_none() {
                        continue;
                    }
                    let (Some(Some(pipeline)), Some(Some(material)), Some(Some(mesh))) = (
                        self.pipelines
                            .entries
                            .get(prepass_pipeline as usize)
                            .filter(|e| e.immediate_size == 0)
                            .map(|e| e.pipeline.as_ref().map(|p| (p, e.needs_defaults))),
                        self.mirrors
                            .materials
                            .get(batch.material as usize)
                            .map(|m| m.as_ref().and_then(|m| m.gpu.as_ref())),
                        self.mirrors
                            .meshes
                            .get(batch.mesh as usize)
                            .map(Option::as_ref),
                    ) else {
                        continue;
                    };
                    if prepass_pipeline != current_pipeline {
                        pass.set_pipeline(pipeline.0);
                        if pipeline.1 {
                            pass.set_vertex_buffer(2, core.defaults_buffer.slice(..));
                        }
                        current_pipeline = prepass_pipeline;
                    }
                    if batch.material != current_material {
                        pass.set_bind_group(1, Some(&material.group1), &[]);
                        match &material.group2 {
                            Group2Bind::None => {}
                            Group2Bind::Owned(g) => pass.set_bind_group(2, Some(g), &[]),
                            Group2Bind::Raw(g) => pass.set_bind_group(2, Some(&**g), &[]),
                        }
                        current_material = batch.material;
                    }
                    if batch.mesh != current_mesh {
                        pass.set_vertex_buffer(0, mesh.vertex.slice(..));
                        if let Some((buffer, format)) = &mesh.index {
                            pass.set_index_buffer(buffer.slice(..), *format);
                        }
                        current_mesh = batch.mesh;
                    }
                    let indirect = match culled {
                        Some(((plan, slot), culler)) => {
                            pass.set_vertex_buffer(
                                1,
                                culler.instances(plan, phase, batch.first_instance),
                            );
                            direct_bound = false;
                            Some(culler.args(slot, phase))
                        }
                        None => {
                            if !direct_bound {
                                pass.set_vertex_buffer(
                                    1,
                                    core.instances.slice(..main_instance_bytes),
                                );
                                direct_bound = true;
                            }
                            None
                        }
                    };
                    let instances =
                        batch.first_instance..batch.first_instance + batch.instance_count;
                    draw_mesh(&mut pass, mesh, instances, indirect);
                    stats.prepass_draw_calls += 1;
                }
            }
        }
        if let (Some(settings), Some(ssao), Some(depth)) = (
            occlusion,
            self.ssao.as_mut(),
            self.attachments.depth_sampled.as_ref(),
        ) {
            let camera = scene.camera();
            ssao.encode(
                device,
                &mut encoder,
                uploads,
                depth,
                self.attachments.samples,
                self.attachments.generation,
                camera.projection_matrix(aspect),
                camera.projection.is_orthographic(),
                &settings,
            )?;
            stats.ambient_occlusion_passes = 2;
        }
        if let (Some(_), Some(culler), Some(depth)) = (
            tiles,
            self.light_tiles.as_mut(),
            self.attachments.depth_sampled.as_ref(),
        ) {
            culler.encode(
                device,
                &mut encoder,
                uploads,
                depth,
                self.attachments.samples,
                self.attachments.generation,
                scene.camera(),
                lights.records.len() as u32,
            )?;
        }

        {
            let (view, resolve_target, store) = match &self.attachments.msaa {
                Some(msaa) => (msaa, Some(scene_color), wgpu::StoreOp::Discard),
                None => (scene_color, None, wgpu::StoreOp::Store),
            };
            let mut color_attachments = vec![Some(wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(clear_color(scene.clear_color(), encode_srgb)),
                    store,
                },
            })];
            // The transparency sums start empty (no colour, revealage 1)
            // and never leave tile memory.
            if let Some((accum, reveal)) = self.attachments.oit.as_ref().filter(|_| transparency) {
                for (view, clear) in [
                    (accum, wgpu::Color::TRANSPARENT),
                    (reveal, wgpu::Color::WHITE),
                ] {
                    color_attachments.push(Some(wgpu::RenderPassColorAttachment {
                        view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(clear),
                            store: wgpu::StoreOp::Discard,
                        },
                    }));
                }
            }
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("engine main pass"),
                color_attachments: &color_attachments,
                depth_stencil_attachment: self.attachments.depth.as_ref().map(|depth| {
                    wgpu::RenderPassDepthStencilAttachment {
                        view: depth,
                        depth_ops: Some(wgpu::Operations {
                            load: if prepass.is_some() {
                                wgpu::LoadOp::Load
                            } else {
                                wgpu::LoadOp::Clear(1.0)
                            },
                            store: wgpu::StoreOp::Discard,
                        }),
                        stencil_ops: None,
                    }
                }),
                timestamp_writes: timestamp_destination
                    .as_ref()
                    .map(|d| d.pass_writes(prepass.is_none(), true)),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_bind_group(0, Some(&core.frame_group), &[]);
            pass.set_bind_group(3, shadow_group, &[]);
            let mut direct_bound = false;
            let mut current_pipeline = u32::MAX;
            let mut current_material = u32::MAX;
            let mut current_mesh = u32::MAX;
            // Immediate data last written: (block size, source node). The
            // pass keeps it across pipeline changes, so a draw needing the
            // same bytes for a block of the same size writes nothing.
            let mut current_immediates: Option<(u32, Option<u32>)> = None;
            // The sky first, behind everything: it neither tests nor writes
            // depth, so draws that skip depth writes still cover it, and
            // tile-based GPUs discard the sky's hidden fragments.
            if let Some((pipeline, group)) = &sky {
                pass.set_pipeline(pipeline);
                pass.set_bind_group(1, Some(group), &[]);
                pass.draw(0..3, 0..1);
                stats.draw_calls += 1;
            }
            // Without order-independent transparency every batch is drawn
            // in draw-list order. With it, the opaque ones come first, then
            // the blended ones that add to the sums, the composite of the
            // sums, and last the other blended ones, back to front.
            let stages: &[Option<DrawStage>] = if transparency {
                &[
                    Some(DrawStage::Opaque),
                    Some(DrawStage::Accumulate),
                    Some(DrawStage::Sorted),
                ]
            } else {
                &[None]
            };
            for &stage in stages {
                if stage == Some(DrawStage::Sorted) && stats.transparency_draw_calls > 0 {
                    if let Some(composite) = &composite {
                        pass.set_pipeline(composite);
                        pass.draw(0..3, 0..1);
                        stats.draw_calls += 1;
                        current_pipeline = u32::MAX;
                    }
                }
                for (position, batch) in batches.iter().enumerate() {
                    if stage.is_some_and(|stage| {
                        self.pipelines
                            .entries
                            .get(batch.pipeline as usize)
                            .is_none_or(|e| e.stage != stage)
                    }) {
                        continue;
                    }
                    let (Some(Some(pipeline)), Some(Some(material)), Some(Some(mesh))) = (
                        self.pipelines
                            .entries
                            .get(batch.pipeline as usize)
                            .map(|e| e.pipeline.as_ref().map(|p| (p, e.needs_defaults))),
                        self.mirrors
                            .materials
                            .get(batch.material as usize)
                            .map(|m| m.as_ref().and_then(|m| m.gpu.as_ref())),
                        self.mirrors
                            .meshes
                            .get(batch.mesh as usize)
                            .map(Option::as_ref),
                    ) else {
                        continue;
                    };
                    if batch.pipeline != current_pipeline {
                        pass.set_pipeline(pipeline.0);
                        if pipeline.1 {
                            pass.set_vertex_buffer(2, core.defaults_buffer.slice(..));
                        }
                        current_pipeline = batch.pipeline;
                        stats.pipeline_switches += 1;
                    }
                    let immediate_size =
                        self.pipelines.entries[batch.pipeline as usize].immediate_size;
                    if immediate_size > 0
                        && current_immediates != Some((immediate_size, batch.immediates))
                    {
                        let data = batch
                            .immediates
                            .and_then(|node| scene.nodes.get_by_index(node))
                            .and_then(|node| node.immediates.as_ref())
                            .map_or(&[][..], |data| data.as_bytes());
                        // Every byte of the block must be written before a
                        // draw; what the node's data does not cover is zero.
                        let size = immediate_size as usize;
                        let len = data.len().min(size);
                        if len > 0 {
                            pass.set_immediates(0, &data[..len]);
                        }
                        if len < size {
                            pass.set_immediates(len as u32, &IMMEDIATE_ZEROS[..size - len]);
                        }
                        current_immediates = Some((immediate_size, batch.immediates));
                        stats.immediate_writes += 1;
                    }
                    if batch.material != current_material {
                        pass.set_bind_group(1, Some(&material.group1), &[]);
                        match &material.group2 {
                            Group2Bind::None => {}
                            Group2Bind::Owned(g) => pass.set_bind_group(2, Some(g), &[]),
                            Group2Bind::Raw(g) => pass.set_bind_group(2, Some(&**g), &[]),
                        }
                        current_material = batch.material;
                    }
                    if batch.mesh != current_mesh {
                        pass.set_vertex_buffer(0, mesh.vertex.slice(..));
                        if let Some((buffer, format)) = &mesh.index {
                            pass.set_index_buffer(buffer.slice(..), *format);
                        }
                        current_mesh = batch.mesh;
                    }
                    let culled = cull_plan
                        .as_ref()
                        .and_then(|plan| plan.slots[position].map(|slot| (plan, slot)))
                        .zip(self.occlusion.as_ref());
                    let indirect = match culled {
                        Some(((plan, slot), culler)) => {
                            pass.set_vertex_buffer(
                                1,
                                culler.instances(plan, List::Main, batch.first_instance),
                            );
                            direct_bound = false;
                            Some(culler.args(slot, List::Main))
                        }
                        None => {
                            if !direct_bound && main_instance_bytes > 0 {
                                pass.set_vertex_buffer(
                                    1,
                                    core.instances.slice(..main_instance_bytes),
                                );
                                direct_bound = true;
                            }
                            None
                        }
                    };
                    let instances =
                        batch.first_instance..batch.first_instance + batch.instance_count;
                    draw_mesh(&mut pass, mesh, instances, indirect);
                    stats.draw_calls += 1;
                    if stage == Some(DrawStage::Accumulate) {
                        stats.transparency_draw_calls += 1;
                    }
                    stats.instances += batch.instance_count;
                    stats.triangles += mesh.triangles * u64::from(batch.instance_count);
                }
            }
        }
        if let (Some(plan), Some(culler)) = (&cull_plan, self.occlusion.as_ref()) {
            if let Some((buffer, offset)) = self.occlusion_counts.take() {
                culler.encode_counts(&mut encoder, plan, &buffer, offset);
            }
        }

        // The scene colour is a floating-point texture of the renderer's:
        // map it into the output before any hook sees the output.
        if let (Some(mapper), Some(hdr)) = (
            self.tone_mapper
                .as_mut()
                .filter(|_| tone_mapping != ToneMapping::None),
            self.attachments.intermediate.as_ref(),
        ) {
            let glow = match (bloom, self.bloomer.as_mut()) {
                (Some(bloom), Some(bloomer)) => bloomer
                    .encode(
                        device,
                        &mut encoder,
                        uploads,
                        hdr,
                        scene_color_generation,
                        (target.width, target.height),
                        &bloom,
                        scene.exposure(),
                    )?
                    .map(|out| {
                        stats.bloom_levels = out.levels;
                        BloomInput {
                            view: out.view,
                            id: out.id,
                            intensity: bloom.intensity / out.levels as f32,
                        }
                    }),
                _ => None,
            };
            mapper.encode(
                device,
                &mut encoder,
                uploads,
                hdr,
                scene_color_generation,
                target.color_view,
                target.format,
                tone_mapping,
                scene.exposure(),
                glow,
            )?;
        }

        stage!(FrameStage::AfterMainPass);
        with_context!(&mut encoder, |ctx| hooks.after_main_pass(&mut ctx));
        stage!(FrameStage::AfterFrame);
        if !stages.contains(FrameStage::AfterFrame) {
            commands.push(finish(device, encoder)?);
        }

        stats.upload_bytes = uploads.pending_bytes().saturating_sub(staged_before);
        let capacities = (
            self.draws.capacity(),
            self.sort_scratch.capacities(),
            uploads.capacities(),
            self.shadow_scratch_capacities(),
        );
        if capacities != capacities_before {
            self.scratch_growth += 1;
        }
        self.frame_index += 1;
        features.sample_count = stats.sample_count;
        self.effective_features = Some(features);
        stats.encode_time = started.elapsed();
        Ok(EncodedFrames { commands, stats })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manual_srgb_only_for_unorm_display_formats() {
        assert!(needs_manual_srgb(wgpu::TextureFormat::Rgba8Unorm));
        assert!(needs_manual_srgb(wgpu::TextureFormat::Bgra8Unorm));
        assert!(!needs_manual_srgb(wgpu::TextureFormat::Rgba8UnormSrgb));
        assert!(!needs_manual_srgb(wgpu::TextureFormat::Bgra8UnormSrgb));
        assert!(!needs_manual_srgb(wgpu::TextureFormat::Rgba16Float));
    }

    #[test]
    fn clear_color_is_encoded_for_unorm_targets() {
        let c = clear_color(Color::rgb(0.5, 0.0, 1.0), true);
        assert!((c.r - 0.7353).abs() < 1e-3, "{c:?}");
        assert!(
            c.g.abs() < 1e-6 && (c.b - 1.0).abs() < 1e-6 && c.a == 1.0,
            "{c:?}"
        );
        let raw = clear_color(Color::rgb(0.5, 0.0, 1.0), false);
        assert_eq!(raw.r, 0.5);
    }
}
