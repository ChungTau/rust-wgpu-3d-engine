//! Frame encoding: the instance buffer, frame globals, the main pass over
//! the sorted draw list and the frame hooks around it.

use std::time::Instant;

use engine_core::Color;
use engine_core::color::linear_to_srgb;

use crate::streaming::geometry::ResidentCut;
use crate::streaming::session::{FrameUses, ResidentLease, SessionError};

use super::features::{self, FeatureInputs, FeatureStatus};
use super::frame_encoding::{ForwardAttachments, FrameView};
use super::grade::{self, ColorGradeReport, ColorGradeStatus};
use super::light_grid::{ForwardLightingMode, ViewRequest};
use super::mirrors::{Group2Bind, MaterialBindings, MaterialGpu, MeshMirror, Mirrors};
use super::occlusion::{self, List};
use super::oit;
use super::pipeline_cache::{DrawStage, PipelineEntry, Pipelines};
use super::samples::SampleKey;
use super::shared::{InstanceUpload, InstanceUploadKey, create_buffer, instance_capacity};
use super::streaming::geometry::{DrawMesh, ShadowProjections};
use super::streaming::{DrawPass, DrawReads, PassPins, ReceiptView, Streaming, stream_error};
use super::tone_map::{BloomInput, GradeInput};
use super::{
    AttachmentLoad, FrameAttachment, FrameDiagnostics, FramePass, FrameResource, FrameWork,
};
use super::{FeatureNeeds, PostProcessReport, RenderStats, Renderer, SsaoResolution, ToneMapping};
use super::{LIGHT_GRID_SIZE, shadows};
use crate::draw_list;
use crate::error::{RenderError, SceneError};
use crate::ext;
use crate::handle::{MaterialHandle, NodeHandle};
use crate::hooks::{FrameContext, FrameHooks, FrameStage, FrameStages};
use crate::pipeline::{CookedShaderKey, Group2Key, TargetKey};
use crate::scene::Scene;
use crate::scope;
use crate::target::{AttachmentIdleStatus, AttachmentKey, FrameTarget, PoolAccess};
use crate::uniforms::{
    EnvironmentGlobals, FrameGlobals, FrameGlobalsInput, INSTANCE_STRIDE, InstanceRecord,
    MAX_LOCAL_LIGHTS, MAX_TILED_LIGHTS,
};
use crate::upload::UploadQueue;

/// Zeros for the part of an immediate data block a node does not cover.
static IMMEDIATE_ZEROS: [u8; crate::shader::MAX_IMMEDIATE_SIZE as usize] =
    [0; crate::shader::MAX_IMMEDIATE_SIZE as usize];

/// The trial targets large single-node writes (at least 80 KiB).
const MIN_REUSED_INSTANCES: u32 = 1024;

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

enum FrameCommands {
    Single(wgpu::CommandBuffer),
    Staged(Vec<wgpu::CommandBuffer>),
}

enum EncodeMode<'a> {
    Single,
    Staged,
    Engine(Option<(FrameUses, &'a ResidentLease)>),
}

/// Allocates a command list only when a hook splits the frame.
fn stage_buffers(stages: FrameStages) -> Option<Vec<wgpu::CommandBuffer>> {
    (!stages.is_empty()).then(|| {
        let tail = usize::from(!stages.contains(FrameStage::AfterFrame));
        Vec::with_capacity(2 * stages.bits().count_ones() as usize + tail)
    })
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

pub(super) fn mul_color(a: Color, b: Color) -> Color {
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

fn bind_material(
    pass: &mut wgpu::RenderPass<'_>,
    bindings: &MaterialBindings,
    streaming: Option<&mut Streaming>,
    used: &mut PassPins,
    color_write: bool,
) -> Result<u32, RenderError> {
    let binds = match bindings {
        MaterialBindings::DeferredUnlit => {
            return Err(RenderError::Validation(
                "legacy draw reached a deferred Unlit bind group".into(),
            ));
        }
        MaterialBindings::Group1(group1) => {
            pass.set_bind_group(1, Some(group1), &[]);
            1
        }
        MaterialBindings::Owned(group1, group2) => {
            pass.set_bind_group(1, Some(group1), &[]);
            pass.set_bind_group(2, Some(group2), &[]);
            2
        }
        MaterialBindings::Raw(group1, group2) => {
            pass.set_bind_group(1, Some(group1), &[]);
            pass.set_bind_group(2, Some(group2.as_ref()), &[]);
            2
        }
        MaterialBindings::Streamed(groups) => {
            pass.set_bind_group(1, Some(&groups.group1), &[]);
            let group2 = match &groups.group2 {
                Group2Bind::None => None,
                Group2Bind::Owned(group2) => Some(group2),
                Group2Bind::Raw(group2) => Some(group2.as_ref()),
            };
            if let Some(group2) = group2 {
                pass.set_bind_group(2, Some(group2), &[]);
            }
            let streaming = streaming.ok_or_else(|| stream_error(SessionError::HostNotAttached))?;
            streaming.queue_draw_pins(&mut used.buffers, groups.pins.iter().flatten())?;
            used.color_write = color_write;
            for pin in groups.textures.iter().flatten() {
                streaming.queue_texture_pin(used, pin)?;
            }
            1 + u32::from(group2.is_some())
        }
    };
    Ok(binds)
}

type PreparedShadows = (
    Option<(shadows::Cascades, u32)>,
    Option<super::local_shadows::LocalShadowPlan>,
);

#[derive(Clone, Copy)]
enum BatchPass {
    Depth,
    Main(Option<DrawStage>),
}

struct DrawableBatch<'a> {
    entry: &'a PipelineEntry,
    pipeline: &'a wgpu::RenderPipeline,
    material: &'a MaterialGpu,
    mesh: DrawMesh<'a>,
}

/// The same check guards the admission estimate and the real material bind.
fn drawable_batch<'a>(
    mirrors: &'a Mirrors,
    pipelines: &'a Pipelines,
    cut: Option<&'a ResidentCut>,
    batch: &draw_list::Batch,
    pass: BatchPass,
) -> Option<DrawableBatch<'a>> {
    let pipeline = match pass {
        BatchPass::Depth => batch.prepass?,
        BatchPass::Main(_) => batch.pipeline,
    };
    let entry = pipelines.entries.get(pipeline as usize)?;
    match pass {
        BatchPass::Depth if entry.immediate_size != 0 => return None,
        BatchPass::Main(Some(stage)) if entry.stage != stage => return None,
        _ => {}
    }
    let pipeline = entry.pipeline.as_ref()?;
    let material = mirrors
        .materials
        .get(batch.material as usize)?
        .as_ref()?
        .gpu
        .as_ref()?;
    let mesh = DrawMesh::resolve(mirrors, cut, batch.mesh)?;
    Some(DrawableBatch {
        entry,
        pipeline,
        material,
        mesh,
    })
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

#[allow(clippy::too_many_arguments)]
fn encode_mesh(
    pass: &mut wgpu::RenderPass<'_>,
    mesh: DrawMesh<'_>,
    mesh_index: u32,
    current_mesh: &mut u32,
    instances: std::ops::Range<u32>,
    indirect: Option<(&wgpu::Buffer, u64)>,
    pins: &mut PassPins,
    color: bool,
    allow_geometry_batches: bool,
    ranges: Option<&[super::static_ranges::DrawRange]>,
) -> Result<(u32, u64), RenderError> {
    match mesh {
        DrawMesh::Ordinary(mesh) => {
            if mesh_index != *current_mesh {
                pass.set_vertex_buffer(0, mesh.vertex.slice(..));
                if let Some((buffer, format)) = &mesh.index {
                    pass.set_index_buffer(buffer.slice(..), *format);
                }
                *current_mesh = mesh_index;
            }
            let count = u64::from(instances.end - instances.start);
            if let Some(ranges) = ranges
                && indirect.is_none()
                && mesh.index.is_some()
            {
                let mut triangles = 0;
                for range in ranges {
                    pass.draw_indexed(range.indices.clone(), 0, instances.clone());
                    triangles += u64::from((range.indices.end - range.indices.start) / 3);
                }
                return Ok((ranges.len() as u32, triangles.saturating_mul(count)));
            }
            draw_mesh(pass, mesh, instances, indirect);
            Ok((1, mesh.triangles.saturating_mul(count)))
        }
        DrawMesh::Paged(paged) => {
            *current_mesh = u32::MAX;
            if indirect.is_some() {
                return Err(stream_error(SessionError::InvalidUse));
            }
            paged.encode_with_batching(pass, instances, pins, color, allow_geometry_batches)
        }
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
        let (commands, stats) =
            self.encode_frames(device, scene, target, hooks, uploads, EncodeMode::Single)?;
        match commands {
            FrameCommands::Single(commands) => Ok(EncodedFrame { commands, stats }),
            FrameCommands::Staged(_) => Err(RenderError::Hook(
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
        let (commands, stats) =
            self.encode_frames(device, scene, target, hooks, uploads, EncodeMode::Staged)?;
        let commands = match commands {
            FrameCommands::Single(command) => vec![command],
            FrameCommands::Staged(commands) => commands,
        };
        Ok(EncodedFrames { commands, stats })
    }

    /// Records a frame for a host that consumes its command buffers in
    /// order. A frame without stages needs no command list.
    #[doc(hidden)]
    pub fn encode_commands(
        &mut self,
        device: &wgpu::Device,
        scene: &mut Scene,
        target: &FrameTarget<'_>,
        hooks: &mut dyn FrameHooks,
        uploads: &mut UploadQueue,
    ) -> Result<
        (
            impl Iterator<Item = wgpu::CommandBuffer> + use<>,
            RenderStats,
        ),
        RenderError,
    > {
        self.encode_command_sequence(device, scene, target, hooks, uploads, EncodeMode::Staged)
    }

    /// Records the draw and the host's already reserved copy destination in the same receipt.
    /// The host appends its actual copy after all returned command buffers.
    pub(crate) fn encode_commands_with_readback(
        &mut self,
        device: &wgpu::Device,
        scene: &mut Scene,
        target: &FrameTarget<'_>,
        hooks: &mut dyn FrameHooks,
        uploads: &mut UploadQueue,
        readback: Option<(FrameUses, &ResidentLease)>,
    ) -> Result<
        (
            impl Iterator<Item = wgpu::CommandBuffer> + use<>,
            RenderStats,
        ),
        RenderError,
    > {
        self.encode_command_sequence(
            device,
            scene,
            target,
            hooks,
            uploads,
            EncodeMode::Engine(readback),
        )
    }

    fn encode_command_sequence(
        &mut self,
        device: &wgpu::Device,
        scene: &mut Scene,
        target: &FrameTarget<'_>,
        hooks: &mut dyn FrameHooks,
        uploads: &mut UploadQueue,
        mode: EncodeMode<'_>,
    ) -> Result<
        (
            impl Iterator<Item = wgpu::CommandBuffer> + use<>,
            RenderStats,
        ),
        RenderError,
    > {
        let (commands, stats) = self.encode_frames(device, scene, target, hooks, uploads, mode)?;
        let (single, staged) = match commands {
            FrameCommands::Single(command) => (Some(command), Vec::new()),
            FrameCommands::Staged(commands) => (None, commands),
        };
        Ok((single.into_iter().chain(staged), stats))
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
        mode: EncodeMode<'_>,
    ) -> Result<(FrameCommands, RenderStats), RenderError> {
        self.clear_resource_budget_violation();
        uploads.begin_ordinary_admission(self.resource_budget().ordinary_upload_bytes_per_frame);
        let engine_owns_submission = matches!(mode, EncodeMode::Engine(_));
        let access = self.attachment_access(engine_owns_submission, hooks);
        let measurement = self.pipeline_measurement.clone();
        let result = super::precache::metrics::scoped(measurement, || {
            self.record_frames(device, scene, target, hooks, uploads, mode)
        });
        let frames = match uploads.end_ordinary_admission() {
            Some(violation) => Err(self.reject_resource_budget(violation)),
            None => result,
        };
        if frames.is_ok() {
            self.attachments.recorded(access);
            if !engine_owns_submission {
                self.expose_recorded_shadow_maps();
            }
            self.record_resource_lifetime(engine_owns_submission);
        }
        if let Err(error) = &frames {
            self.abandon_shadow_frame();
            self.post_process_report = PostProcessReport::default();
            self.color_grade_report = ColorGradeReport::default();
            if matches!(error, RenderError::Validation(_))
                && let Some(streaming) = &mut self.streaming
            {
                streaming.retry_texture_copies();
            }
            self.abandon_stream_recording();
            self.discard_cooked_bake();
            if let Some(core) = &mut self.core {
                core.instance_upload = None;
            }
            if let RenderError::Validation(message) = error {
                self.quarantine_raw_materials(message);
            }
        }
        frames
    }

    fn attachment_access(
        &self,
        engine_owns_submission: bool,
        hooks: &dyn FrameHooks,
    ) -> PoolAccess {
        if !(hooks as &dyn std::any::Any).is::<crate::NoHooks>() {
            PoolAccess::CustomHooks
        } else if !engine_owns_submission {
            PoolAccess::Unproven
        } else if self.resource_pressure() != super::ResourcePressure::Normal {
            PoolAccess::Pressure
        } else {
            PoolAccess::Ordered
        }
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
                .is_some_and(|gpu| matches!(&gpu.group2_key, Group2Key::Raw(_)));
            if !raw {
                continue;
            }
            material.gpu = None;
            self.quarantine
                .push((index, material.generation, material.revision));
            quarantined.push(index);
        }
        if !quarantined.is_empty() {
            self.static_index.invalidate();
        }
        for index in quarantined {
            self.record(RenderError::Scene(SceneError::InvalidMaterial(format!(
                "material {index}: its raw bind group was in a frame that failed validation \
                 (skipped until the material changes): {message}"
            ))));
        }
    }

    fn plan_stream_reads(
        &self,
        device: &wgpu::Device,
        scene: &Scene,
        view: ReceiptView,
        culling: bool,
        cut: Option<&ResidentCut>,
        active_shadows: [bool; 2],
    ) -> DrawReads {
        let limits = device.limits();
        let supports_emissive = crate::pipeline::supports_cooked_emissive(&limits);
        let batches = &self.draw_batches;
        let cullable = |batch: &draw_list::Batch| {
            batch.cull
                && scene.meshes.get_by_index(batch.mesh).is_some()
                && self
                    .mirrors
                    .meshes
                    .get(batch.mesh as usize)
                    .is_some_and(Option::is_some)
        };
        let second_depth = culling
            && self.occlusion.is_some()
            && occlusion::frame_fits(
                &limits,
                self.draws
                    .iter()
                    .map(|draw| u64::from(draw.instances))
                    .sum::<u64>() as u32,
                batches.iter().filter(|batch| cullable(batch)).count(),
            );
        let draw_main = |batch| {
            drawable_batch(
                &self.mirrors,
                &self.pipelines,
                cut,
                batch,
                BatchPass::Main(None),
            )
        };
        let environment_reads = scene
            .environment()
            .filter(|_| {
                self.environment
                    .as_ref()
                    .is_some_and(|baked| baked.is_cooked())
            })
            .map_or(0, |environment| {
                let sky = environment.skybox && self.ibl.is_some();
                usize::from(sky)
                    + usize::from(sky || batches.iter().any(|batch| draw_main(batch).is_some()))
            });
        let mut reads = DrawReads::new(environment_reads, view.readback);
        for batch in batches {
            let mut main = None;
            let mut depth = None;
            let mut note = |pass, gpu| {
                if let Some(generation) = scene.materials.live_generation(batch.material) {
                    self.plan_stream_material_reads(
                        scene,
                        MaterialHandle::from_raw_parts(batch.material, generation),
                        gpu,
                        pass,
                        &mut reads,
                        supports_emissive,
                    );
                }
            };
            if let Some(DrawableBatch { material, mesh, .. }) = draw_main(batch) {
                note(DrawPass::Main, material);
                main = mesh.geometry_read();
            }
            if let Some(DrawableBatch { material, mesh, .. }) =
                drawable_batch(&self.mirrors, &self.pipelines, cut, batch, BatchPass::Depth)
            {
                note(DrawPass::DepthFirst, material);
                if second_depth && cullable(batch) {
                    note(DrawPass::DepthSecond, material);
                }
                depth = mesh.geometry_read();
            }
            if let Some(main) = main {
                reads.note_geometry(DrawPass::Main, main);
            }
            if let Some(depth) = depth {
                reads.note_geometry(DrawPass::DepthFirst, depth);
            }
        }
        for (domain, (active, map)) in active_shadows
            .into_iter()
            .zip([&self.shadow_map, &self.local_shadow_map])
            .enumerate()
        {
            if active && let Some(map) = map {
                map.plan_reads(
                    cut,
                    &self.mirrors,
                    domain == 1,
                    &mut reads,
                    |index, gpu, pass, reads| {
                        if let Some(generation) = scene.materials.live_generation(index) {
                            self.plan_stream_mask_reads(
                                scene,
                                MaterialHandle::from_raw_parts(index, generation),
                                gpu,
                                pass,
                                reads,
                            );
                        }
                    },
                );
            }
        }
        reads
    }

    /// Records the frame; if its commands fail validation, nothing of it is
    /// returned, and the materials with a raw bind group it drew are
    /// skipped from then on until they change (wgpu cannot tell which draw
    /// was invalid; the renderer checks everything else it binds itself).
    fn record_frames(
        &mut self,
        device: &wgpu::Device,
        scene: &mut Scene,
        target: &FrameTarget<'_>,
        hooks: &mut dyn FrameHooks,
        uploads: &mut UploadQueue,
        mode: EncodeMode<'_>,
    ) -> Result<(FrameCommands, RenderStats), RenderError> {
        let access = self.attachment_access(matches!(mode, EncodeMode::Engine(_)), hooks);
        let (allow_stages, readback) = match mode {
            EncodeMode::Single => (false, None),
            EncodeMode::Staged => (true, None),
            EncodeMode::Engine(readback) => (true, readback),
        };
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
        self.begin_resource_policy(scene, uploads)?;
        self.light_grid.start_frame();
        if self.device.as_ref() != Some(device) {
            // Only replacing a live device makes a new generation. Explicit invalidation
            // has already cleared the old state and may have been followed by stream rebinding.
            if self.device.is_some() {
                self.invalidate_device();
            }
            self.device = Some(device.clone());
        }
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
            oit_in_build: oit::in_build(),
            // Asked only when it matters: the adapter info allocates.
            oit_on_device: self.settings.order_independent_transparency
                && oit::in_build()
                && oit::on_device(device),
        });
        if !self.settings.tiled_lighting
            && self.forward_lighting_mode != ForwardLightingMode::WorldGrid
        {
            // The lighting route needs the extended path. Keep the legacy requested mask
            // tied to RenderSettings while reporting the pass as effective.
            features.tiled_lighting = FeatureStatus::Implied;
        }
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
        // Tiled lighting shades up to MAX_TILED_LIGHTS local lights.
        let tiled = features.tiled_lighting.is_effective();
        let prepass_on = features.depth_prepass.is_effective();
        let depth_usage = if occlusion.is_some() || culling {
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING
        } else if prepass_on {
            wgpu::TextureUsages::RENDER_ATTACHMENT
        } else {
            crate::target::TRANSIENT
        };
        #[cfg(test)]
        let depth_usage = if self.static_index.city_test_depth.is_some() {
            (depth_usage - wgpu::TextureUsages::TRANSIENT_ATTACHMENT)
                | wgpu::TextureUsages::COPY_SRC
        } else {
            depth_usage
        };
        let attachment_key = AttachmentKey {
            width: target.width,
            height: target.height,
            color: main_format,
            requested_samples: self.settings.sample_count,
            depth: self.settings.depth_format,
            // The depth prepass leaves its depth for the main pass (and
            // the occlusion pass), so the buffer cannot be memoryless then.
            depth_usage,
            intermediate,
        };
        let oit_requested = features.order_independent_transparency.is_effective();
        let mut attachment_plan = self.attachments.plan(attachment_key, oit_requested, access);
        let admitted =
            self.admit_renderer_gpu(scene, device, attachment_key, attachment_plan, &features);
        if admitted.is_err()
            && !attachment_plan.uses_idle()
            && self
                .resource_budget_violation()
                .is_some_and(|violation| violation.limit == super::BudgetLimit::RendererGpu)
            && self.attachments.has_idle()
        {
            self.attachments.evict_idle(AttachmentIdleStatus::GpuBudget);
            self.clear_resource_budget_violation();
            attachment_plan = self.attachments.plan(attachment_key, oit_requested, access);
            self.admit_renderer_gpu(scene, device, attachment_key, attachment_plan, &features)?;
        } else {
            admitted?;
        }
        // Taken now, so a failed encode drops the request.
        let timestamp_destination = self.timestamp_destination.take();
        let capacities_before = (
            self.draws.capacity(),
            self.draw_batches.capacity(),
            self.sort_scratch.capacities(),
            self.light_selection.capacities(),
            self.light_grid.capacities(),
            uploads.capacities(),
            self.shadow_scratch_capacities(),
            self.stream_pass_scratch_capacities(),
        );
        let (staged_before, writes_before) = if self.diagnostics_enabled {
            uploads.pending_totals()
        } else {
            (uploads.pending_bytes(), 0)
        };

        // From here on this frame's writes are a batch: if this encode fails
        // below and the caller discards them, the next encode rolls back.
        self.open_batch(uploads);
        if self.synced_scene != Some(scene.id()) {
            self.trim_stream_pass_scratch();
            self.clear_cooked_environment();
        }
        let receipt_view = ReceiptView {
            scene: scene.id(),
            revision: scene.revision(),
            generation: self.device_generation,
            settings: self.settings,
            size: [target.width, target.height],
            format: target.format,
            intermediate: hook_intermediate,
            readback: readback.is_some(),
        };
        self.release_cluster_cache_for_pressure();
        let readback =
            self.begin_stream_recording(scene, device, uploads, readback, receipt_view)?;
        let mut geometry = self.geometry_cut();
        if self.synced_revision == 0 || self.synced_scene != Some(scene.id()) {
            self.static_index.invalidate();
        }
        self.ensure_core(device, uploads);
        self.sync_resources(device, scene, uploads);

        let selection = self
            .attachments
            .ensure(device, attachment_plan)
            .map_err(RenderError::InvalidTarget)?;
        self.resolved_samples = Some((
            SampleKey {
                color: main_format,
                depth: self.settings.depth_format,
                requested: self.settings.sample_count,
            },
            self.attachments.active.samples,
        ));
        // An active set swap changes the identities even when it was a hit.
        // The caller's output has a fresh identity every frame.
        if selection.changed || self.attachments.active.intermediate.is_none() {
            self.scene_color_generation += 1;
        }
        if access == PoolAccess::CustomHooks {
            self.attachments.expose_active();
        }
        let scene_color_generation = self.scene_color_generation;
        let oit_ready = selection.oit;
        let mut target_key = TargetKey {
            color: main_format,
            depth: self.settings.depth_format,
            samples: self.attachments.active.samples,
            oit: oit_ready,
        };
        // The blended draws that add to the transparency sums need the
        // composite to reach the target: without it (reported once, when
        // its creation fails) they are drawn sorted, as without the setting.
        let composite = if oit_ready {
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
        let transparency = composite.is_some();
        target_key.oit = transparency;
        if oit_requested && !transparency {
            features.order_independent_transparency = FeatureStatus::UnsupportedDevice;
        }

        let mut stats = RenderStats {
            sample_count: self.attachments.active.samples,
            ..RenderStats::default()
        };
        let aspect = target.width as f32 / target.height as f32;
        let view = FrameView::new(scene.camera(), aspect, self.settings.frustum_culling);
        let mut diagnostics = self.diagnostics_enabled.then(|| {
            FrameDiagnostics::new(
                self.frame_index,
                self.device_generation,
                receipt_view.size,
                target.format,
                features,
            )
        });
        self.prepare_spatial(scene, view.frustum.as_ref());
        self.select_lods(scene);
        // Bloom needs the floating-point scene colour of tone mapping.
        let bloom = scene_bloom.filter(|_| features.bloom.is_effective());
        let grade = grade::select(
            scene,
            &self.mirrors,
            device,
            tone_mapping != ToneMapping::None,
            hook_intermediate.is_some(),
        );
        if grade.is_err()
            && let Some(mapper) = &mut self.tone_mapper
        {
            mapper.clear_grade_binding();
        }
        let needs = FeatureNeeds {
            tone_mapping: (tone_mapping != ToneMapping::None).then_some(target.format),
            grade: grade.is_ok(),
            bloom: bloom.is_some(),
            ambient_occlusion: occlusion.is_some(),
            occlusion_culling: culling,
        };
        // The passes this frame needs and does not have yet are created
        // while the draws are built.
        self.invalidate_cooked_draw_snapshot();
        let city_pass = scene.city_cells.is_some()
            && prepass_on
            && !culling
            && !transparency
            && target_key.depth == Some(wgpu::TextureFormat::Depth32Float)
            && (&*hooks as &dyn std::any::Any).is::<crate::NoHooks>();
        let before_draws = stats;
        let build_draws = |renderer: &mut Renderer,
                           scene: &Scene,
                           cut: Option<&ResidentCut>,
                           stats: &mut RenderStats| {
            renderer.with_feature_passes(device, needs, |renderer| {
                renderer.build_draws(device, scene, target_key, &view, prepass_on, cut, stats)?;
                renderer.filter_city_cells(scene, &view, receipt_view.size, city_pass, stats);
                draw_list::sort(&mut renderer.draws, &mut renderer.sort_scratch);
                Ok::<(), RenderError>(())
            })?
        };
        build_draws(self, scene, geometry.as_deref(), &mut stats)?;
        let mut batch_summary = draw_list::collect_batches(&self.draws, &mut self.draw_batches);
        let shadow_stamp = self.shadow_frame_stamp(scene, [target.width, target.height], access);
        let prepare_shadows = |renderer: &mut Renderer,
                               scene: &Scene,
                               cut: Option<&ResidentCut>,
                               stats: &mut RenderStats|
         -> Result<PreparedShadows, RenderError> {
            let shadow =
                renderer.prepare_shadows(device, scene, aspect, cut, shadow_stamp, stats)?;
            let camera = scene.camera();
            renderer.light_selection.select(
                &scene.lights,
                view.frustum.as_ref(),
                camera.position(),
                if tiled {
                    MAX_TILED_LIGHTS
                } else {
                    MAX_LOCAL_LIGHTS
                },
            );
            stats.local_lights = renderer.light_selection.records.len() as u32;
            stats.local_lights_dropped = renderer.light_selection.dropped;
            let local_shadow =
                renderer.prepare_local_shadows(device, scene, cut, shadow_stamp, stats)?;
            Ok((shadow, local_shadow))
        };
        let needs_plan = self.needs_stream_read_plan();
        let mut shadow_plan = needs_plan
            .then(|| prepare_shadows(self, scene, geometry.as_deref(), &mut stats))
            .transpose()?;
        if needs_plan {
            let active_shadows = |plan: &Option<PreparedShadows>| {
                plan.as_ref().map_or([false; 2], |(directional, local)| {
                    [directional.is_some(), local.is_some()]
                })
            };
            let mut reads = self.plan_stream_reads(
                device,
                scene,
                receipt_view,
                culling,
                geometry.as_deref(),
                active_shadows(&shadow_plan),
            );
            if self.geometry_receipt_overflow(&reads)
                && reads.geometry_contributors().next().is_some()
            {
                let mut previous = reads.geometry_progress();
                let rebuild_limit = previous.1.saturating_add(1);
                for step in 0..rebuild_limit {
                    let Some(cut) = geometry.as_deref() else {
                        break;
                    };
                    if !self.relieve_geometry_receipt(cut, &reads, receipt_view, step == 0)? {
                        break;
                    }
                    geometry = self.geometry_cut();
                    stats = RenderStats {
                        pipelines_created: stats.pipelines_created,
                        ..before_draws
                    };
                    build_draws(self, scene, geometry.as_deref(), &mut stats)?;
                    batch_summary = draw_list::collect_batches(&self.draws, &mut self.draw_batches);
                    shadow_plan = Some(prepare_shadows(
                        self,
                        scene,
                        geometry.as_deref(),
                        &mut stats,
                    )?);
                    reads = self.plan_stream_reads(
                        device,
                        scene,
                        receipt_view,
                        culling,
                        geometry.as_deref(),
                        active_shadows(&shadow_plan),
                    );
                    let remaining = reads.geometry_progress();
                    if remaining.0 >= previous.0 && remaining.1 >= previous.1 {
                        return Err(stream_error(SessionError::Capacity));
                    }
                    previous = remaining;
                }
                if self.geometry_receipt_overflow(&reads) {
                    return Err(stream_error(SessionError::Capacity));
                }
            }
            let cut = geometry.as_deref();
            if self.admit_stream_uploads(device, uploads, &mut reads, receipt_view)? {
                self.sync_resources(device, scene, uploads);
                self.recheck_spatial(scene);
                stats = RenderStats {
                    pipelines_created: stats.pipelines_created,
                    ..before_draws
                };
                build_draws(self, scene, cut, &mut stats)?;
                batch_summary = draw_list::collect_batches(&self.draws, &mut self.draw_batches);
                if shadow_plan.is_some() {
                    shadow_plan = Some(prepare_shadows(self, scene, cut, &mut stats)?);
                }
                reads = self.plan_stream_reads(
                    device,
                    scene,
                    receipt_view,
                    culling,
                    cut,
                    active_shadows(&shadow_plan),
                );
            }
            self.verify_stream_read_plan(&reads)?;
        }
        let cut = geometry.as_deref();
        let (shadow, local_shadow) = match shadow_plan {
            Some(plan) => plan,
            None => prepare_shadows(self, scene, cut, &mut stats)?,
        };
        if shadow.is_none()
            && let Some(map) = &mut self.shadow_map
        {
            map.invalidate_reuse();
        }
        if local_shadow.is_none()
            && let Some(map) = &mut self.local_shadow_map
        {
            map.invalidate_reuse();
        }
        self.observe_cooked_draws(
            scene,
            device,
            [target.width, target.height],
            target.format,
            shadow.as_ref(),
            local_shadow.as_ref(),
        );

        let bake =
            self.prepare_environment(device, scene, uploads, &mut stats, readback.is_some())?;
        let (cluster_plan, visibility_passes) =
            if self.cluster.is_some() || self.visibility.is_some() {
                let hooks_type: &dyn std::any::Any = &*hooks;
                let camera = scene.camera();
                let near = match camera.projection {
                    engine_core::Projection::Perspective { near, .. }
                    | engine_core::Projection::Orthographic { near, .. } => near,
                };
                let environment_reads = 2 * usize::from(
                    self.environment
                        .as_ref()
                        .is_some_and(|environment| environment.is_cooked())
                        && scene.environment().is_some(),
                );
                let input = super::cluster::Input {
                    scene,
                    cut,
                    output: ReceiptView {
                        intermediate,
                        ..receipt_view
                    },
                    view: super::cluster::gpu::GpuView {
                        vp: view.view_projection,
                        view: view.view,
                        projection: view.projection,
                        extent: receipt_view.size,
                        perspective: matches!(
                            camera.projection,
                            engine_core::Projection::Perspective { .. }
                        ),
                        near,
                        bias: scene.lod_bias(),
                    },
                    samples: stats.sample_count,
                    compatible: bake.is_none()
                        && !culling
                        && !transparency
                        && !draw_list::reference()
                        && hooks_type.is::<crate::hooks::NoHooks>(),
                    environment_reads,
                };
                let kind = |renderer: &Renderer, batch: &draw_list::Batch| {
                    let drawable = drawable_batch(
                        &renderer.mirrors,
                        &renderer.pipelines,
                        cut,
                        batch,
                        BatchPass::Main(None),
                    )?;
                    Some(
                        matches!(drawable.mesh, DrawMesh::Paged(_))
                            && drawable.material.prepass
                            && drawable.material.shader.is_builtin()
                            && drawable.material.state.color_write
                            && drawable.entry.immediate_size == 0,
                    )
                };
                let clusters = if self.cluster.is_some() {
                    self.prepare_clusters(device, uploads, input, kind)?
                } else {
                    None
                };
                let visibility = if self.visibility.is_some() {
                    let cut_epoch = cut.map_or(0, ResidentCut::epoch);
                    let frame = self.begin_visibility_frame(
                        scene,
                        input.output,
                        input.view.vp,
                        input.samples,
                        cut_epoch,
                    );
                    if let Some(frame) = frame {
                        if let Some(diagnostics) = &mut diagnostics {
                            diagnostics.stream_frame = Some((frame.frame, frame.attempt));
                        }
                        let compatible = input.compatible
                            && !prepass_on
                            && occlusion.is_none()
                            && !tiled
                            && shadow.is_none()
                            && local_shadow.is_none()
                            && self.light_selection.records.is_empty()
                            && scene.environment().is_none()
                            && tone_mapping == ToneMapping::None
                            && scene_bloom.is_none();
                        self.prepare_visibility(
                            device,
                            uploads,
                            &input,
                            super::cluster::visibility::Target {
                                frame,
                                color: target.color_view,
                                compatible,
                            },
                            clusters.as_ref(),
                            kind,
                        )?
                    } else {
                        None
                    }
                } else {
                    None
                };
                (clusters, visibility)
            } else {
                (None, None)
            };
        self.prepare_unlit_table(device, scene, target_key, uploads, &mut stats)?;
        let lights = &self.light_selection;
        let provisional = self
            .cooked_environment
            .as_ref()
            .and_then(|state| state.pending.as_ref());
        let baked = provisional
            .map(|pending| &pending.baked)
            .or(self.environment.as_ref());
        if let (true, Some(baked), Some(diagnostics)) = (bake.is_some(), baked, &mut diagnostics) {
            baked.record_passes(diagnostics);
        }
        let environment = scene.environment().zip(baked).map(|(e, baked)| (*e, baked));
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

        let mut static_ranges = self.static_ranges.as_deref_mut();
        if let Some(ranges) = &mut static_ranges
            && (prepass_on
                || culling
                || transparency
                || shadow.is_some()
                || local_shadow.is_some()
                || visibility_passes.is_some()
                || self.streaming.is_some()
                || view.frustum.is_none())
        {
            ranges.invalidate();
            static_ranges = None;
        }
        if let (Some(ranges), Some(frustum)) = (static_ranges.as_deref_mut(), &view.frustum) {
            let planes = frustum.planes().map(|plane| plane.to_array());
            let mut table_runs = core.unlit_table.runs().iter().peekable();
            ranges.prepare(
                scene,
                &self.draws,
                &self.draw_batches,
                &planes,
                &view.view_projection,
                |position, batch| {
                    while table_runs
                        .peek()
                        .is_some_and(|run| run.end_batch <= position)
                    {
                        table_runs.next();
                    }
                    let in_table = table_runs
                        .peek()
                        .is_some_and(|run| run.start_batch <= position);
                    if in_table {
                        return None;
                    }
                    let drawable = drawable_batch(
                        &self.mirrors,
                        &self.pipelines,
                        cut,
                        batch,
                        BatchPass::Main(None),
                    )?;
                    let DrawMesh::Ordinary(mesh) = drawable.mesh else {
                        return None;
                    };
                    if drawable.material.cooked_shader() == CookedShaderKey::Public
                        && !drawable.material.state.blend.is_blended()
                        && drawable.material.state.color_write
                        && drawable.entry.immediate_size == 0
                    {
                        mesh.static_ranges
                            .as_ref()
                            .filter(|ranges| ranges.supports_shader(drawable.material.shader))
                    } else {
                        None
                    }
                },
            );
        }

        // Instance data: the main pass's in sorted draw order, then the
        // shadow casters' and the local shadow casters', each caster once
        // however many layers draw it (`shadows::plan_runs`).
        let total_instances = batch_summary.instances;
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
            core.instance_upload = None;
        }
        // A single instanced node preserves the order within its only main
        // draw even as the camera moves. Confirm the full layout is just
        // that draw, in addition to requiring shadows and culling off.
        // Outstanding deferrals can still write this buffer. Wait for
        // them before recording any new key, regardless of flush order.
        let instance_key = match self.draws.as_slice() {
            [draw]
                if draw.instances >= MIN_REUSED_INSTANCES
                    && scene.node_count() == 1
                    && instance_bytes == main_instance_bytes
                    && self.settings.shadow_map_size == 0
                    && self.settings.local_shadow_map_size == 0
                    && !self.settings.occlusion_culling
                    && self.deferred.is_empty() =>
            {
                scene
                    .instance_data_revision()
                    .zip(scene.nodes.live_generation(draw.node))
                    .map(|(revision, generation)| InstanceUploadKey {
                        scene: scene.id(),
                        revision,
                        node: NodeHandle::from_raw_parts(draw.node, generation),
                        count: draw.instances,
                    })
            }
            _ => None,
        };
        let reuse_instances = instance_key
            .is_some_and(|key| core.instance_upload == Some(InstanceUpload::Resident(key)));
        if !reuse_instances {
            // A write can supersede the previous contents even if encoding
            // fails later and the caller still flushes its partial batch.
            core.instance_upload = None;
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
        }

        // Occlusion culling: which batches the GPU tests.
        let batches = &self.draw_batches;
        let cull_plan = match (culling, self.occlusion.as_mut()) {
            (true, Some(culler)) => {
                let mirrors = &self.mirrors;
                let meshes = &scene.meshes;
                culler.prepare(
                    device,
                    uploads,
                    batches,
                    |mesh| {
                        let bounds = meshes.get_by_index(mesh)?.info.bounds;
                        let elements = mirrors.meshes.get(mesh as usize)?.as_ref()?.element_count;
                        Some((bounds, elements))
                    },
                    &core.instances,
                    total_instances as u32,
                    view.view_projection,
                    (target.width, target.height),
                    self.occlusion_counts.is_some(),
                )?
            }
            _ => None,
        };
        if let Some(plan) = &cull_plan {
            stats.occlusion_culled_draws = plan.slots.iter().flatten().count() as u32;
            stats.occlusion_tested_instances = plan.tested;
        }

        // The view layout is private to built-in forward shaders.
        let lighting_mode = self.forward_lighting_mode;
        let view_lighting_compatible = !lighting_mode.uses_view()
            || (self.visibility.is_none()
                && (&*hooks as &dyn std::any::Any).is::<crate::NoHooks>()
                && batches.iter().all(|batch| {
                    self.mirrors
                        .materials
                        .get(batch.material as usize)
                        .and_then(Option::as_ref)
                        .and_then(|material| material.gpu.as_ref())
                        .is_none_or(|material| material.shader.is_builtin())
                }));
        let grid = self.light_grid.prepare(
            device,
            uploads,
            &lights.records,
            lights.records.len() > MAX_LOCAL_LIGHTS,
            ViewRequest {
                mode: lighting_mode,
                compatible: view_lighting_compatible,
                size: [target.width, target.height],
                camera: scene.camera().projection,
                view: view.view,
                projection: view.projection,
            },
        )?;
        let mut lighting_report = grid.report;
        lighting_report.input_lights = scene.lights.len().min(u32::MAX as usize) as u32;
        lighting_report.selected_lights = stats.local_lights;
        lighting_report.excluded_by_cap = lights.dropped;
        lighting_report.frustum_culled = lights.culled;
        stats.light_tiles = match lighting_report.effective {
            ForwardLightingMode::WorldGrid => LIGHT_GRID_SIZE * LIGHT_GRID_SIZE,
            _ => lighting_report.view_cells,
        };
        let encode_srgb = needs_manual_srgb(main_format);
        let globals = FrameGlobals::new(
            &FrameGlobalsInput {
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
                tiled_lights: if grid.lights != 0 {
                    lights.records.len().min(MAX_TILED_LIGHTS) as u32
                } else {
                    0
                },
                light_grid: grid.layout.map(|l| (l.rows, l.texels)),
            },
            view.view,
            view.view_projection,
        );
        uploads.stage_buffer(&core.frame_buffer, 0, bytemuck::bytes_of(&globals))?;

        let stages = hooks.stages();
        if let Some(diagnostics) = &mut diagnostics {
            let hooks_type: &dyn std::any::Any = &*hooks;
            diagnostics.has_custom_hooks = !hooks_type.is::<crate::hooks::NoHooks>();
        }
        if !allow_stages && !stages.is_empty() {
            return Err(RenderError::Hook(
                "hooks record stages: use Renderer::encode_frame".into(),
            ));
        }
        let new_encoder = |label| {
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) })
        };
        let mut staged_commands = stage_buffers(stages);
        // The environment bake, if any, comes first in the frame's encoder.
        let cooked_bake_encoded = bake.is_some()
            && self
                .cooked_environment
                .as_ref()
                .is_some_and(|state| state.pending.is_some());
        let mut encoder = bake.unwrap_or_else(|| new_encoder("engine frame"));
        if !cooked_bake_encoded && let Some(streaming) = &self.streaming {
            streaming.encode_texture_copies(&mut encoder);
        }
        let (compact_dispatches, frozen_draws) = cluster_plan
            .as_ref()
            .map_or((0, false), |plan| plan.compact_work());
        let cluster_commands = cluster_plan.as_ref().is_some_and(|plan| {
            let compute = plan.encode_compute(&mut encoder);
            let readback = plan.encode_copy(&mut encoder);
            if let Some(diagnostics) = &mut diagnostics {
                if compute {
                    diagnostics.record(
                        FramePass::ClusterCull,
                        1,
                        &[],
                        &[FrameResource::ClusterCulling],
                        &[],
                        FrameWork::compute(1),
                    );
                }
                if compact_dispatches != 0 {
                    diagnostics.record(
                        FramePass::ClusterCompact,
                        1,
                        &[FrameResource::ClusterCulling],
                        &[FrameResource::ClusterCompaction],
                        &[],
                        FrameWork {
                            dispatches: compact_dispatches,
                            pipeline_binds: 1,
                            bind_group_calls: compact_dispatches,
                            ..FrameWork::default()
                        },
                    );
                }
                if readback {
                    diagnostics.record(
                        FramePass::ClusterReadback,
                        1,
                        &[FrameResource::ClusterCulling],
                        &[FrameResource::Readback],
                        &[],
                        FrameWork::default(),
                    );
                }
            }
            compute
        });
        let scene_color = self
            .attachments
            .active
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
                if let Some(commands) = staged_commands.as_mut().filter(|_| stages.contains($stage))
                {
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

        let mut geometry_work = [[0_u64; 2]; 4];
        let mut history_textures_complete = true;
        let shadow_map = match (&shadow, &self.shadow_map) {
            (Some((cascades, _)), Some(map)) => {
                let view_proj = cascades.fits.map(|fit| fit.view_proj);
                let (layers, work, geometry) = map.encode(
                    &mut encoder,
                    uploads,
                    &view_proj[..cascades.count],
                    &self.mirrors,
                    core,
                    main_instance_bytes..shadow_instance_bytes,
                    cut,
                    &mut self.streaming,
                )?;
                geometry_work[2] = geometry;
                stats.shadow_draw_calls = work.draws;
                self.shadow_reuse_report.directional = map.reuse_report(layers);
                if let Some(diagnostics) = &mut diagnostics {
                    diagnostics.record(
                        FramePass::DirectionalShadows,
                        layers,
                        &[],
                        &[],
                        &[Some(FrameAttachment::stored(
                            FrameResource::DirectionalShadow,
                            AttachmentLoad::Clear,
                        ))],
                        work,
                    );
                }
                Some(map)
            }
            _ => None,
        };
        let local_shadow_map = match (&local_shadow, &self.local_shadow_map) {
            (Some(plan), Some(map)) => {
                let (layers, work, geometry) = map.encode(
                    &mut encoder,
                    uploads,
                    plan.view_proj(),
                    &self.mirrors,
                    core,
                    shadow_instance_bytes..instance_bytes,
                    cut,
                    &mut self.streaming,
                )?;
                geometry_work[3] = geometry;
                stats.local_shadow_draw_calls = work.draws;
                self.shadow_reuse_report.local = map.reuse_report(layers);
                if let Some(diagnostics) = &mut diagnostics {
                    diagnostics.record(
                        FramePass::LocalShadows,
                        layers,
                        &[],
                        &[],
                        &[Some(FrameAttachment::stored(
                            FrameResource::LocalShadow,
                            AttachmentLoad::Clear,
                        ))],
                        work,
                    );
                }
                Some(map)
            }
            _ => None,
        };
        let mut post_process = PostProcessReport::default();
        let occlusion_target = match (occlusion, self.ssao.as_mut()) {
            (Some(_), Some(ssao)) => Some(ssao.prepare(device, (target.width, target.height))),
            _ => None,
        };
        let ssao_work = occlusion_target.as_ref().map(|target| target.work);
        // What `@group(3)` binds: ambient occlusion, light grid, shadow
        // map, environment, local shadow map, tiled lights (0 for
        // placeholders).
        let ids = [
            occlusion_target.as_ref().map_or(0, |t| t.id),
            grid.texture,
            shadow_map.map_or(0, |m| m.id),
            environment.map_or(0, |(_, baked)| baked.id),
            local_shadow_map.map_or(0, |m| m.id),
            grid.lights,
        ];
        if self.group3.as_ref().is_none_or(|(k, _)| *k != ids) {
            let (cube, flat) = &core.environment_placeholders;
            let baked = environment.map(|(_, baked)| baked);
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
                    light_grid: self
                        .light_grid
                        .view(&grid)
                        .unwrap_or(&core.light_grid_placeholder),
                    tiled_lights: self
                        .light_grid
                        .lights(&grid)
                        .unwrap_or(&core.tiled_lights_placeholder),
                },
            );
            self.group3 = Some((ids, group));
        }
        let shadow_group = self.group3.as_ref().map(|(_, g)| g);

        let view_lighting_compute = lighting_report.view_dispatches != 0;
        if view_lighting_compute {
            let timestamps = timestamp_destination.as_ref().map(|destination| {
                wgpu::ComputePassTimestampWrites {
                    query_set: &destination.queries,
                    beginning_of_pass_write_index: Some(destination.first),
                    end_of_pass_write_index: None,
                }
            });
            self.light_grid.encode_view(&mut encoder, timestamps);
            if let Some(diagnostics) = &mut diagnostics {
                diagnostics.record(
                    FramePass::ViewLightMasks,
                    1,
                    &[],
                    &[FrameResource::LocalLightMask],
                    &[],
                    FrameWork::compute(1),
                );
            }
        }

        // The depth prepass: the opaque draws that take part write the
        // depth buffer first, so the main pass shades only the surface in
        // front at each pixel. Instance ranges are the main pass's.
        let prepass = self
            .attachments
            .active
            .depth
            .as_ref()
            .filter(|_| occlusion.is_some() || batch_summary.has_prepass);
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
                        if let Some(diagnostics) = &mut diagnostics {
                            diagnostics.record(
                                FramePass::OcclusionFirst,
                                1,
                                &[FrameResource::OcclusionHistory],
                                &[FrameResource::PreviousOcclusion],
                                &[],
                                FrameWork::compute(1),
                            );
                        }
                    }
                    (List::SecondPhase, Some(plan), Some(culler)) => {
                        if let Some(depth) = self.attachments.active.depth_sampled.as_ref() {
                            let dispatches = culler.encode_second(
                                device,
                                &mut encoder,
                                plan,
                                depth,
                                self.attachments.active.samples,
                                self.attachments.generation,
                            );
                            if let (Some(dispatches), Some(diagnostics)) =
                                (dispatches, &mut diagnostics)
                            {
                                let pyramid_inputs =
                                    [FrameResource::Depth, FrameResource::DepthPyramid];
                                diagnostics.record(
                                    FramePass::DepthPyramid,
                                    1,
                                    &pyramid_inputs[..1 + usize::from(dispatches > 1)],
                                    &[FrameResource::DepthPyramid],
                                    &[],
                                    FrameWork::compute(dispatches),
                                );
                                diagnostics.record(
                                    FramePass::OcclusionSecond,
                                    1,
                                    &[FrameResource::DepthPyramid, FrameResource::OcclusionHistory],
                                    &[
                                        FrameResource::CurrentOcclusion,
                                        FrameResource::OcclusionHistory,
                                    ],
                                    &[],
                                    FrameWork::compute(1),
                                );
                            }
                        }
                    }
                    _ => {}
                }
                let first = phase == List::FirstPhase;
                let mut streamed_pins = self
                    .streaming
                    .as_deref_mut()
                    .map_or_else(PassPins::default, Streaming::take_pass_pins);
                let depth_ops = wgpu::Operations {
                    load: if first {
                        wgpu::LoadOp::Clear(1.0)
                    } else {
                        wgpu::LoadOp::Load
                    },
                    store: wgpu::StoreOp::Store,
                };
                let mut work = FrameWork::default();
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("engine depth prepass"),
                    color_attachments: &[],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: depth,
                        depth_ops: Some(depth_ops),
                        stencil_ops: None,
                    }),
                    timestamp_writes: timestamp_destination
                        .as_ref()
                        .filter(|_| first && !view_lighting_compute)
                        .map(|d| d.pass_writes(true, false)),
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_bind_group(0, Some(&core.frame_group), &[]);
                pass.set_bind_group(3, shadow_group, &[]);
                work.bind_group_calls = 2;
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
                        .and_then(|plan| plan.slots[position].map(|slot| (plan, slot)));
                    // The second phase draws only the culled batches.
                    if !first && culled.is_none() {
                        continue;
                    }
                    let Some(DrawableBatch {
                        entry,
                        pipeline,
                        material,
                        mesh,
                    }) = drawable_batch(
                        &self.mirrors,
                        &self.pipelines,
                        cut,
                        batch,
                        BatchPass::Depth,
                    )
                    else {
                        continue;
                    };
                    if prepass_pipeline != current_pipeline {
                        pass.set_pipeline(pipeline);
                        if entry.needs_defaults {
                            pass.set_vertex_buffer(2, core.defaults_buffer.slice(..));
                        }
                        current_pipeline = prepass_pipeline;
                        work.pipeline_binds += 1;
                    }
                    // All skips are above this point. This batch will issue a draw,
                    // including when indirect culling later rejects every instance.
                    if batch.material != current_material {
                        work.bind_group_calls += bind_material(
                            &mut pass,
                            material.bindings(),
                            self.streaming.as_deref_mut(),
                            &mut streamed_pins,
                            false,
                        )?;
                        current_material = batch.material;
                    }
                    let indirect = match culled {
                        Some((plan, slot)) => {
                            pass.set_vertex_buffer(1, plan.instances(phase, batch.first_instance));
                            direct_bound = false;
                            Some(plan.args(slot, phase))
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
                    let (calls, _) = encode_mesh(
                        &mut pass,
                        mesh,
                        batch.mesh,
                        &mut current_mesh,
                        instances,
                        indirect,
                        &mut streamed_pins,
                        false,
                        material.shader.is_builtin(),
                        None,
                    )?;
                    work.draws = work.draws.saturating_add(calls);
                }
                stats.prepass_draw_calls = stats.prepass_draw_calls.saturating_add(work.draws);
                if let Some(diagnostics) = &mut diagnostics {
                    let reads: &[FrameResource] = match (first, cull_plan.is_some()) {
                        (_, false) => &[],
                        (true, true) => &[FrameResource::PreviousOcclusion],
                        (false, true) => &[FrameResource::CurrentOcclusion],
                    };
                    diagnostics.record(
                        if first {
                            FramePass::DepthPrepass
                        } else {
                            FramePass::DepthPrepassSecond
                        },
                        1,
                        reads,
                        &[],
                        &[Some(FrameAttachment::new(
                            FrameResource::Depth,
                            depth_ops,
                            None,
                        ))],
                        work,
                    );
                }
                for (total, count) in geometry_work[1].iter_mut().zip(streamed_pins.geometry_work) {
                    *total = total.saturating_add(count);
                }
                if let Some(streaming) = &mut self.streaming {
                    streaming.record_pass_pins(streamed_pins, false, None)?;
                }
            }
        }
        let mut ambient_commands = false;
        if let (Some(settings), Some(ssao), Some(depth)) = (
            occlusion,
            self.ssao.as_mut(),
            self.attachments.active.depth_sampled.as_ref(),
        ) {
            let camera = scene.camera();
            let recorded = ssao.encode(
                device,
                &mut encoder,
                uploads,
                depth,
                self.attachments.active.samples,
                self.attachments.generation,
                view.projection,
                camera.projection.is_orthographic(),
                &settings,
            )?;
            ambient_commands = recorded;
            if recorded {
                stats.ambient_occlusion_passes = 2;
                post_process.ambient_occlusion = ssao_work;
                if let Some(diagnostics) = &mut diagnostics {
                    let blur_inputs = [FrameResource::RawAmbientOcclusion, FrameResource::Depth];
                    let blur_reads = 1 + usize::from(
                        self.post_process_quality.ambient_occlusion == SsaoResolution::Half,
                    );
                    for (pass, input, output) in [
                        (
                            FramePass::AmbientOcclusion,
                            &[FrameResource::Depth][..],
                            FrameResource::RawAmbientOcclusion,
                        ),
                        (
                            FramePass::AmbientOcclusionBlur,
                            &blur_inputs[..blur_reads],
                            FrameResource::AmbientOcclusion,
                        ),
                    ] {
                        diagnostics.record(
                            pass,
                            1,
                            input,
                            &[],
                            &[Some(FrameAttachment::stored(output, AttachmentLoad::Clear))],
                            FrameWork::fullscreen(1),
                        );
                    }
                }
            }
        }

        if let Some(visibility) = &visibility_passes {
            visibility.encode(
                &mut encoder,
                &core.frame_group,
                clear_color(scene.clear_color(), encode_srgb),
                timestamp_destination.as_ref(),
                cluster_commands,
                diagnostics.as_mut(),
            )?;
            let (calls, triangles, instances) = visibility.work();
            geometry_work[0] = [u64::from(calls), triangles];
            stats.draw_calls = stats.draw_calls.saturating_add(calls + 1);
            stats.instances = stats.instances.saturating_add(instances);
            stats.triangles = stats.triangles.saturating_add(triangles);
        } else {
            let attachments =
                ForwardAttachments::new(&self.attachments, target.color_view, prepass.is_some());
            #[cfg(test)]
            let attachments = {
                let mut attachments = attachments;
                if self.static_index.city_test_depth.is_some() {
                    attachments.depth_ops.store = wgpu::StoreOp::Store;
                }
                attachments
            };
            let color_ops = attachments.color_ops(clear_color(scene.clear_color(), encode_srgb));
            let main_attachment = Some(wgpu::RenderPassColorAttachment {
                view: attachments.color_view,
                depth_slice: None,
                resolve_target: attachments.resolve_target,
                ops: color_ops,
            });
            let mut color_attachments = [main_attachment, None, None];
            // The transparency sums start empty (no colour, revealage 1)
            // and never leave tile memory.
            let color_attachments = if let Some((accum, reveal)) = self
                .attachments
                .active
                .oit
                .as_ref()
                .filter(|_| transparency)
            {
                for (slot, (view, clear)) in color_attachments[1..].iter_mut().zip([
                    (accum, wgpu::Color::TRANSPARENT),
                    (reveal, wgpu::Color::WHITE),
                ]) {
                    *slot = Some(wgpu::RenderPassColorAttachment {
                        view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(clear),
                            store: wgpu::StoreOp::Discard,
                        },
                    });
                }
                &color_attachments[..]
            } else {
                &color_attachments[..1]
            };
            let mut streamed_pins = self
                .streaming
                .as_deref_mut()
                .map_or_else(PassPins::default, Streaming::take_pass_pins);
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("engine main pass"),
                color_attachments,
                depth_stencil_attachment: attachments.depth_view.map(|depth| {
                    wgpu::RenderPassDepthStencilAttachment {
                        view: depth,
                        depth_ops: Some(attachments.depth_ops),
                        stencil_ops: None,
                    }
                }),
                timestamp_writes: timestamp_destination
                    .as_ref()
                    .map(|d| d.pass_writes(prepass.is_none() && !view_lighting_compute, true)),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_bind_group(0, Some(&core.frame_group), &[]);
            pass.set_bind_group(3, shadow_group, &[]);
            let mut work = FrameWork {
                bind_group_calls: 2,
                ..FrameWork::default()
            };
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
                work.bind_group_calls += 1;
                work.pipeline_binds += 1;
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
                let mut table_runs = core.unlit_table.runs().iter().peekable();
                let mut table_end = 0;
                let mut table_bound = None;
                if stage == Some(DrawStage::Sorted)
                    && stats.transparency_draw_calls > 0
                    && let Some(composite) = &composite
                {
                    pass.set_pipeline(composite);
                    work.pipeline_binds += 1;
                    pass.draw(0..3, 0..1);
                    stats.draw_calls += 1;
                    current_pipeline = u32::MAX;
                }
                for (position, batch) in batches.iter().enumerate() {
                    if position < table_end {
                        continue;
                    }
                    if let Some(run) = table_runs.next_if(|run| run.start_batch == position) {
                        // The plan covers only ordinary draws in this pass.
                        // Its range names the same records in the same order.
                        let Some(mesh) = self
                            .mirrors
                            .meshes
                            .get(batch.mesh as usize)
                            .and_then(Option::as_ref)
                        else {
                            return Err(RenderError::Validation(
                                "Unlit table mesh unavailable".to_owned(),
                            ));
                        };
                        if table_bound != Some(batch.pipeline) {
                            let Some((pipeline, group)) = core.unlit_table.binding(run) else {
                                return Err(RenderError::Validation(
                                    "Unlit table binding unavailable".to_owned(),
                                ));
                            };
                            pass.set_pipeline(pipeline);
                            if self
                                .pipelines
                                .entries
                                .get(batch.pipeline as usize)
                                .is_some_and(|entry| entry.needs_defaults)
                            {
                                pass.set_vertex_buffer(2, core.defaults_buffer.slice(..));
                            }
                            if table_bound.is_none() {
                                pass.set_bind_group(1, Some(group), &[]);
                                work.bind_group_calls += 1;
                            }
                            table_bound = Some(batch.pipeline);
                            current_pipeline = u32::MAX;
                            current_material = u32::MAX;
                            stats.pipeline_switches += 1;
                        }
                        if !direct_bound {
                            pass.set_vertex_buffer(1, core.instances.slice(..main_instance_bytes));
                            direct_bound = true;
                        }
                        let (calls, triangles) = encode_mesh(
                            &mut pass,
                            DrawMesh::Ordinary(mesh),
                            batch.mesh,
                            &mut current_mesh,
                            batch.first_instance..batch.first_instance + run.count,
                            None,
                            &mut streamed_pins,
                            true,
                            false,
                            None,
                        )?;
                        stats.draw_calls = stats.draw_calls.saturating_add(calls);
                        stats.instances += run.count;
                        stats.triangles = stats.triangles.saturating_add(triangles);
                        table_end = run.end_batch;
                        continue;
                    }
                    table_bound = None;
                    let Some(DrawableBatch {
                        entry,
                        pipeline,
                        material,
                        mesh,
                    }) = drawable_batch(
                        &self.mirrors,
                        &self.pipelines,
                        cut,
                        batch,
                        BatchPass::Main(stage),
                    )
                    else {
                        continue;
                    };
                    let ranges = static_ranges
                        .as_deref()
                        .and_then(|plan| plan.batch(position));
                    if ranges.is_some_and(|ranges| ranges.is_empty()) {
                        stats.nodes_drawn = stats.nodes_drawn.saturating_sub(1);
                        stats.nodes_culled = stats.nodes_culled.saturating_add(1);
                        continue;
                    }
                    if batch.pipeline != current_pipeline {
                        pass.set_pipeline(pipeline);
                        if entry.needs_defaults {
                            pass.set_vertex_buffer(2, core.defaults_buffer.slice(..));
                        }
                        current_pipeline = batch.pipeline;
                        stats.pipeline_switches += 1;
                    }
                    let immediate_size = entry.immediate_size;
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
                    // All skips are above this point. This batch will issue a draw,
                    // including when indirect culling later rejects every instance.
                    if batch.material != current_material {
                        work.bind_group_calls += bind_material(
                            &mut pass,
                            material.bindings(),
                            self.streaming.as_deref_mut(),
                            &mut streamed_pins,
                            material.state.color_write,
                        )?;
                        current_material = batch.material;
                    }
                    if let Some(batch_plan) =
                        cluster_plan.as_ref().and_then(|plan| plan.batch(position))
                    {
                        let DrawMesh::Paged(paged) = mesh else {
                            return Err(stream_error(SessionError::StaleTarget));
                        };
                        batch_plan.validate_material(scene, batch, material)?;
                        let (calls, triangles) = paged.encode_clusters(
                            batch_plan,
                            &mut pass,
                            &core.instances,
                            &mut streamed_pins,
                            material.state.color_write,
                        )?;
                        direct_bound = false;
                        current_mesh = u32::MAX;
                        stats.draw_calls = stats.draw_calls.saturating_add(calls);
                        stats.instances += batch.instance_count;
                        stats.triangles = stats.triangles.saturating_add(triangles);
                        continue;
                    }
                    let culled = cull_plan
                        .as_ref()
                        .and_then(|plan| plan.slots[position].map(|slot| (plan, slot)));
                    let indirect = match culled {
                        Some((plan, slot)) => {
                            pass.set_vertex_buffer(
                                1,
                                plan.instances(List::Main, batch.first_instance),
                            );
                            direct_bound = false;
                            Some(plan.args(slot, List::Main))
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
                    let (calls, triangles) = encode_mesh(
                        &mut pass,
                        mesh,
                        batch.mesh,
                        &mut current_mesh,
                        instances,
                        indirect,
                        &mut streamed_pins,
                        material.state.color_write,
                        material.shader.is_builtin(),
                        ranges,
                    )?;
                    stats.draw_calls = stats.draw_calls.saturating_add(calls);
                    if stage == Some(DrawStage::Accumulate) {
                        stats.transparency_draw_calls =
                            stats.transparency_draw_calls.saturating_add(calls);
                    }
                    stats.instances += batch.instance_count;
                    stats.triangles = stats.triangles.saturating_add(triangles);
                }
            }
            if let Some(diagnostics) = &mut diagnostics {
                work.draws = stats.draw_calls;
                work.pipeline_binds = work.pipeline_binds.saturating_add(stats.pipeline_switches);
                let mut reads = [FrameResource::Depth; 11];
                let mut n = 0;
                for (used, resource) in [
                    (shadow_map.is_some(), FrameResource::DirectionalShadow),
                    (local_shadow_map.is_some(), FrameResource::LocalShadow),
                    (ambient_commands, FrameResource::AmbientOcclusion),
                    (sky.is_some(), FrameResource::EnvironmentSky),
                    (environment.is_some(), FrameResource::EnvironmentSpecular),
                    (cull_plan.is_some(), FrameResource::CurrentOcclusion),
                    (
                        cluster_commands && frozen_draws,
                        FrameResource::ClusterCulling,
                    ),
                    (compact_dispatches != 0, FrameResource::ClusterCompaction),
                    (grid.layout.is_some(), FrameResource::LocalLightMask),
                    (
                        stats.transparency_draw_calls > 0,
                        FrameResource::TransparencyAccumulation,
                    ),
                    (
                        stats.transparency_draw_calls > 0,
                        FrameResource::TransparencyRevealage,
                    ),
                ] {
                    if used {
                        reads[n] = resource;
                        n += 1;
                    }
                }
                let oit = |slot: usize, resource| {
                    color_attachments
                        .get(slot)
                        .and_then(Option::as_ref)
                        .map(|attachment| FrameAttachment::new(resource, attachment.ops, None))
                };
                diagnostics.record(
                    FramePass::Forward,
                    1,
                    &reads[..n],
                    &[],
                    &[
                        Some(FrameAttachment::new(
                            attachments.color,
                            color_ops,
                            attachments.resolve,
                        )),
                        oit(1, FrameResource::TransparencyAccumulation),
                        oit(2, FrameResource::TransparencyRevealage),
                        attachments.depth_view.map(|_| {
                            FrameAttachment::new(FrameResource::Depth, attachments.depth_ops, None)
                        }),
                    ],
                    work,
                );
            }
            geometry_work[0] = streamed_pins.geometry_work;
            if let Some(streaming) = &mut self.streaming {
                let environment = environment.and_then(|(_, baked)| {
                    let cubes = baked.cubes.as_deref()?;
                    let sky = sky.is_some();
                    let specular = stats.draw_calls > 0;
                    (sky || specular).then_some(super::streaming::EnvironmentRead {
                        after: provisional.map(|pending| pending.after),
                        cubes,
                        sky,
                        specular,
                    })
                });
                if self.visibility.is_some() && environment.is_some() {
                    // These passes read the baked cubes. Their leases and the
                    // transient bake-input read are outside material history.
                    history_textures_complete = false;
                }
                streaming.record_pass_pins(streamed_pins, true, environment)?;
            }
        }
        #[cfg(test)]
        self.static_index.capture_city_depth(
            &mut encoder,
            &self.attachments,
            [target.width, target.height],
        );
        if let Some(plan) = &cull_plan
            && let Some((buffer, offset)) = self.occlusion_counts.take()
        {
            plan.encode_counts(&mut encoder, &buffer, offset);
            if let Some(diagnostics) = &mut diagnostics {
                diagnostics.record(
                    FramePass::OcclusionReadback,
                    1,
                    &[FrameResource::CurrentOcclusion],
                    &[FrameResource::Readback],
                    &[],
                    FrameWork::default(),
                );
            }
        }

        let mut grade_report = ColorGradeReport {
            status: grade.map_or_else(|status| status, |_| ColorGradeStatus::TextureUnavailable),
            texture_bytes: 0,
        };
        // The scene colour is a floating-point texture of the renderer's:
        // map it into the output before any hook sees the output.
        if let (Some(mapper), Some(hdr)) = (
            self.tone_mapper
                .as_mut()
                .filter(|_| tone_mapping != ToneMapping::None),
            self.attachments.active.intermediate.as_ref(),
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
                        self.post_process_quality.bloom_max_levels,
                    )?
                    .map(|out| {
                        post_process.bloom = Some(out.work);
                        stats.bloom_levels = out.work.levels;
                        BloomInput {
                            view: out.view,
                            id: out.id,
                            intensity: bloom.intensity / out.work.levels as f32,
                        }
                    }),
                _ => None,
            };
            if let Some(diagnostics) = &mut diagnostics {
                let remaining = stats.bloom_levels.saturating_sub(1);
                for (pass, count, input, load) in [
                    (
                        FramePass::BloomPrefilter,
                        u32::from(stats.bloom_levels > 0),
                        FrameResource::SceneColor,
                        AttachmentLoad::Clear,
                    ),
                    (
                        FramePass::BloomDownsample,
                        remaining,
                        FrameResource::Bloom,
                        AttachmentLoad::Clear,
                    ),
                    (
                        FramePass::BloomUpsample,
                        remaining,
                        FrameResource::Bloom,
                        AttachmentLoad::Load,
                    ),
                ] {
                    diagnostics.record(
                        pass,
                        count,
                        &[input],
                        &[],
                        &[Some(FrameAttachment::stored(FrameResource::Bloom, load))],
                        FrameWork::fullscreen(count),
                    );
                }
            }
            let bloom_used = glow.is_some();
            let lut = grade
                .ok()
                .and_then(|handle| grade::texture_mirror(&self.mirrors, handle));
            let recorded = mapper.encode(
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
                lut.map(|lut| GradeInput {
                    view: &lut.view,
                    epoch: lut.epoch,
                }),
            )?;
            if recorded && let Some(lut) = lut {
                let texture = lut.view.texture();
                grade_report.status = ColorGradeStatus::Applied;
                grade_report.texture_bytes = super::budget::texture_2d_bytes(
                    texture.width(),
                    texture.height(),
                    1,
                    1,
                    texture.format(),
                )
                .unwrap_or_default();
            }
            if recorded && let Some(diagnostics) = &mut diagnostics {
                let input = [FrameResource::SceneColor, FrameResource::Bloom];
                diagnostics.record(
                    FramePass::ToneMap,
                    1,
                    &input[..1 + usize::from(bloom_used)],
                    &[],
                    &[Some(FrameAttachment::stored(
                        FrameResource::Output,
                        AttachmentLoad::Clear,
                    ))],
                    FrameWork::fullscreen(1),
                );
            }
        }

        stage!(FrameStage::AfterMainPass);
        with_context!(&mut encoder, |ctx| hooks.after_main_pass(&mut ctx));
        stage!(FrameStage::AfterFrame);
        let commands = match staged_commands {
            Some(mut commands) => {
                if !stages.contains(FrameStage::AfterFrame) {
                    commands.push(finish(device, encoder)?);
                }
                FrameCommands::Staged(commands)
            }
            None => FrameCommands::Single(finish(device, encoder)?),
        };

        if let Some(cut) = cut.filter(|cut| !cut.is_empty()) {
            self.record_geometry_paint(
                scene,
                cut,
                geometry_work,
                [target.width, target.height],
                ShadowProjections::new(shadow.as_ref(), local_shadow.as_ref()),
            )?;
        }
        self.finish_stream_recording(readback, history_textures_complete)?;
        let staged_after = if let Some(diagnostics) = &mut diagnostics {
            let (staged, writes) = uploads.pending_totals();
            diagnostics.upload_writes = writes.saturating_sub(writes_before);
            diagnostics.upload_bytes = staged.saturating_sub(staged_before);
            staged
        } else {
            uploads.pending_bytes()
        };
        stats.upload_bytes = staged_after.saturating_sub(staged_before);
        let capacities = (
            self.draws.capacity(),
            self.draw_batches.capacity(),
            self.sort_scratch.capacities(),
            self.light_selection.capacities(),
            self.light_grid.capacities(),
            uploads.capacities(),
            self.shadow_scratch_capacities(),
            self.stream_pass_scratch_capacities(),
        );
        if capacities != capacities_before {
            self.scratch_growth += 1;
        }
        self.frame_index += 1;
        features.sample_count = stats.sample_count;
        self.effective_features = Some(features);
        self.forward_lighting_report = Some(lighting_report);
        if let Some(diagnostics) = &mut diagnostics {
            diagnostics.features = features;
            diagnostics.attachment_pool = self.attachments.report();
        }
        self.frame_diagnostics = diagnostics;
        self.post_process_report = post_process;
        self.color_grade_report = grade_report;
        if !reuse_instances && let (Some(key), Some(core)) = (instance_key, &mut self.core) {
            core.instance_upload = Some(InstanceUpload::Staged(key));
        }
        stats.encode_time = started.elapsed();
        Ok((commands, stats))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_staged_command_recording_allocates_a_list() {
        use super::super::scratch_tests::count_allocations;

        let (commands, allocations) = count_allocations(|| stage_buffers(FrameStages::NONE));
        assert!(commands.is_none());
        assert_eq!(allocations, 0);
        let (commands, allocations) = count_allocations(|| stage_buffers(FrameStages::ALL));
        assert!(commands.unwrap().capacity() >= 6);
        assert_eq!(allocations, 1);
    }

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
