//! Cooked HDR conversion uses the selected native allocation and the pack's
//! versioned irradiance. Derived resources are published with frame evidence.

use crate::renderer::precache::metrics::PipelineDevice;

use engine_core::glam::Vec3;

use super::{
    BAKE_WGSL, BakeInput, BakeLevel, BakePlan, BakedEnvironment, CUBE_FORMAT, Environment,
    EnvironmentSource, IblResources, SLOT, ShIrradiance, SourceKey, create_buffer,
};
use crate::RenderError;
use crate::handle::TextureHandle;
use crate::renderer::streaming::{
    BakeCubes, BakeFrameReads, BakeUniforms, SampledView, TexturePin, bake_staging_cost,
};
use crate::renderer::{RenderStats, Renderer};
use crate::scene::Scene;
use crate::streaming::codec::{Decode, NativeEncoding, Sampling, TextureFormat};
use crate::streaming::manifest::TextureRole;
use crate::streaming::session::{AllocationId, FrameId, PassId, SessionError};
use crate::streaming::{Cost, ResourceKey};
use crate::upload::UploadQueue;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct CookedSourceKey {
    pub(super) handle: TextureHandle,
    scene: u64,
    revision: u64,
    key: ResourceKey,
    allocation: AllocationId,
    encoding: NativeEncoding,
    base: u32,
    epoch: u64,
}

impl CookedSourceKey {
    fn is_current(self, scene: &Scene, cube_size: u32) -> bool {
        scene.id() == self.scene
            && scene.environment().is_some_and(|environment| {
                environment.source == EnvironmentSource::Equirect(self.handle)
                    && environment.cube_size == cube_size
            })
            && scene
                .cooked_texture(self.handle)
                .is_some_and(|binding| binding.revision == self.revision)
    }

    fn is_published(self, renderer: &Renderer, scene: &Scene) -> bool {
        renderer
            .resident_info(scene, scene.scoped(self.handle))
            .and_then(|info| info.image)
            .is_some_and(|image| {
                image.allocation == self.allocation
                    && image.source_base == self.base
                    && image.view_epoch == self.epoch
                    && image.encoding == self.encoding
            })
    }
}

struct CookedSource {
    key: CookedSourceKey,
    view: wgpu::TextureView,
    pin: TexturePin,
    dimensions: [u32; 2],
    sh: ShIrradiance,
}

impl CookedSource {
    fn capture(
        scene: &Scene,
        handle: TextureHandle,
        sampled: SampledView<'_>,
        coefficients: [[f32; 3]; 9],
    ) -> Option<Self> {
        let binding = scene.cooked_texture(handle)?;
        Some(Self {
            key: CookedSourceKey {
                handle,
                scene: scene.id(),
                revision: binding.revision,
                key: sampled.lease.key(),
                allocation: sampled.lease.id(),
                encoding: sampled.encoding,
                base: sampled.base,
                epoch: sampled.epoch,
            },
            view: sampled.view.clone(),
            pin: TexturePin {
                handle,
                lease: sampled.lease.clone(),
                epoch: sampled.epoch,
            },
            dimensions: sampled.dimensions,
            sh: ShIrradiance {
                coefficients: coefficients.map(Vec3::from_array),
            },
        })
    }
}

pub(in crate::renderer) struct PendingBake {
    pub(in crate::renderer) baked: BakedEnvironment,
    pub(in crate::renderer) after: PassId,
    frame: FrameId,
}

#[derive(Default)]
pub(in crate::renderer) struct CookedEnvironmentState {
    pub(in crate::renderer) pending: Option<PendingBake>,
    failure: Option<BakeFailure>,
    waiting_budget: Option<Cost>,
}

#[derive(Clone, Copy, PartialEq)]
struct BakeFailure {
    scene: u64,
    handle: TextureHandle,
    revision: u64,
    extent: u32,
    epoch: Option<u64>,
}

pub(super) struct CookedConvert {
    pub(super) sampler: wgpu::Sampler,
    load: Option<(wgpu::BindGroupLayout, wgpu::RenderPipeline)>,
}

pub(super) struct Conversion<'a> {
    pub(super) sampler: &'a wgpu::Sampler,
    pub(super) layout: &'a wgpu::BindGroupLayout,
    pub(super) pipeline: &'a wgpu::RenderPipeline,
}

const SAMPLE: &str = "textureSampleLevel(source_2d, bake_sampler, uv, bake.source_lod).rgb";
const HDR_LOAD_WGSL: &str = "
fn hdr_at(p: vec2<i32>, size: vec2<i32>, mip: i32) -> vec3<f32> {
    let u = ((p.x % size.x) + size.x) % size.x;
    let v = clamp(p.y, 0, size.y - 1);
    return textureLoad(source_2d, vec2<i32>(u, v), mip).rgb;
}

fn hdr_bilinear(uv: vec2<f32>, mip: i32) -> vec3<f32> {
    let size = vec2<i32>(textureDimensions(source_2d, mip));
    let p = uv * vec2<f32>(size) - 0.5;
    let low = vec2<i32>(floor(p));
    let t = fract(p);
    return mix(
        mix(hdr_at(low, size, mip), hdr_at(low + vec2<i32>(1, 0), size, mip), t.x),
        mix(hdr_at(low + vec2<i32>(0, 1), size, mip), hdr_at(low + vec2<i32>(1, 1), size, mip), t.x),
        t.y,
    );
}

fn hdr_sample(uv: vec2<f32>, lod: f32) -> vec3<f32> {
    let last = i32(textureNumLevels(source_2d)) - 1;
    let level = clamp(lod, 0.0, f32(last));
    let low = i32(floor(level));
    return mix(hdr_bilinear(uv, low), hdr_bilinear(uv, min(low + 1, last)), fract(level));
}
";

fn load_converter(
    device: &wgpu::Device,
) -> Result<(wgpu::BindGroupLayout, wgpu::RenderPipeline), RenderError> {
    if BAKE_WGSL.match_indices(SAMPLE).count() != 1 {
        return Err(unavailable("the HDR conversion WGSL anchor changed"));
    }
    let mut source = BAKE_WGSL.replacen(SAMPLE, "hdr_sample(uv, bake.source_lod)", 1);
    source.push_str(HDR_LOAD_WGSL);
    crate::shader::validate_wgsl("cooked HDR equirect", &source).map_err(RenderError::Shader)?;
    let label = Some("engine cooked HDR equirect");
    let (objects, error) = crate::scope::capture(device, || {
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty,
            count: None,
        };
        let tex = |view_dimension, filterable| wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable },
            view_dimension,
            multisampled: false,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label,
            entries: &[
                entry(
                    0,
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(
                            size_of::<super::BakeParams>() as u64
                        ),
                    },
                ),
                entry(1, tex(wgpu::TextureViewDimension::D2, false)),
                entry(2, tex(wgpu::TextureViewDimension::Cube, true)),
                entry(
                    3,
                    wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                ),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label,
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label,
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let pipeline = device.create_feature_pipeline(&wgpu::RenderPipelineDescriptor {
            label,
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_convert"),
                compilation_options: Default::default(),
                targets: &[Some(CUBE_FORMAT.into())],
            }),
            multiview_mask: None,
            cache: None,
        });
        (layout, pipeline)
    });
    match error {
        Some(message) => Err(unavailable(message)),
        None => Ok(objects),
    }
}

fn unavailable(message: impl Into<String>) -> RenderError {
    RenderError::ResourceUnavailable(message.into())
}

impl IblResources {
    fn cooked_conversion(
        &mut self,
        device: &wgpu::Device,
        native: NativeEncoding,
    ) -> Result<(), RenderError> {
        let mode = match (native.decode, native.sampling, native.format) {
            (Decode::Direct, Sampling::Filtering, _) => false,
            (
                Decode::Direct,
                Sampling::TexelLoad,
                TextureFormat::Rgba32Float | TextureFormat::Rgba16Float,
            ) => true,
            _ => {
                return Err(unavailable(
                    "unsupported native sampling contract for cooked HDR environment",
                ));
            }
        };
        let state = self.cooked_convert.get_or_insert_with(|| {
            Box::new(CookedConvert {
                sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                    label: Some("engine cooked equirect sampler"),
                    address_mode_u: wgpu::AddressMode::Repeat,
                    address_mode_v: wgpu::AddressMode::ClampToEdge,
                    mag_filter: wgpu::FilterMode::Linear,
                    min_filter: wgpu::FilterMode::Linear,
                    mipmap_filter: wgpu::MipmapFilterMode::Linear,
                    ..Default::default()
                }),
                load: None,
            })
        });
        if mode && state.load.is_none() {
            state.load = Some(load_converter(device)?);
        }
        Ok(())
    }

    fn prepared_conversion(&self, sampling: Sampling) -> Option<Conversion<'_>> {
        let state = self.cooked_convert.as_ref()?;
        let (layout, pipeline) = match sampling {
            Sampling::TexelLoad => {
                let (layout, pipeline) = state.load.as_ref()?;
                (layout, pipeline)
            }
            _ => (&self.bake_layout, &self.convert),
        };
        Some(Conversion {
            sampler: &state.sampler,
            layout,
            pipeline,
        })
    }
}

impl BakePlan {
    fn pack_uniforms(&self) -> Result<Vec<u8>, RenderError> {
        let size = usize::try_from(self.uniform_size())
            .map_err(|_| unavailable("cooked HDR uniform size"))?;
        let mut bytes = Vec::<u8>::new();
        bytes
            .try_reserve_exact(size)
            .map_err(|_| unavailable("cooked HDR uniform allocation"))?;
        bytes.resize(size, 0);
        let levels = std::iter::once(BakeLevel::Convert)
            .chain((1..self.env.mips).map(BakeLevel::Downsample))
            .chain((0..self.specular.mips).map(BakeLevel::Prefilter));
        let mut slots = bytes.chunks_exact_mut(self.stride as usize);
        for level in levels {
            for face in 0..6 {
                let slot = slots
                    .next()
                    .ok_or_else(|| unavailable("cooked HDR uniform slot"))?;
                let params = self.params(level, face);
                slot[..size_of::<super::BakeParams>()].copy_from_slice(bytemuck::bytes_of(&params));
            }
        }
        Ok(bytes)
    }
}

impl BakedEnvironment {
    pub(in crate::renderer) fn is_cooked(&self) -> bool {
        self.cubes.is_some()
    }
}

impl Renderer {
    pub(in crate::renderer) fn discard_cooked_bake(&mut self) {
        let pending = self
            .cooked_environment
            .as_mut()
            .and_then(|state| state.pending.take());
        if let Some(pending) = pending
            && self
                .group3
                .as_ref()
                .is_some_and(|(ids, _)| ids[3] == pending.baked.id)
        {
            self.group3 = None;
        }
    }

    pub(in crate::renderer) fn clear_cooked_environment(&mut self) {
        if self
            .cooked_environment
            .as_ref()
            .is_some_and(|state| state.pending.is_some())
        {
            if let Some(streaming) = &mut self.streaming {
                streaming.revoke_pending_bake();
            }
            self.discard_cooked_bake();
        }
        if self
            .environment
            .as_ref()
            .is_some_and(BakedEnvironment::is_cooked)
        {
            self.group3 = None;
            self.environment = None;
        }
        self.cooked_environment = None;
    }

    pub(in crate::renderer) fn pending_cooked_bake_current(&self, scene: &Scene) -> bool {
        self.cooked_environment
            .as_ref()
            .and_then(|state| state.pending.as_ref())
            .is_none_or(|pending| {
                matches!(&pending.baked.source, SourceKey::Cooked(key)
                if key.is_current(scene, pending.baked.cube_size))
            })
    }

    pub(in crate::renderer) fn publish_cooked_bake(&mut self, scene: &Scene, id: FrameId) {
        let pending = self
            .cooked_environment
            .as_ref()
            .and_then(|state| state.pending.as_ref());
        let Some(pending) = pending.filter(|pending| pending.frame == id) else {
            return;
        };
        if !matches!(&pending.baked.source, SourceKey::Cooked(key)
            if key.is_current(scene, pending.baked.cube_size) && key.is_published(self, scene))
        {
            self.discard_cooked_bake();
            return;
        }
        if let Some(state) = &mut self.cooked_environment
            && let Some(pending) = state.pending.take()
        {
            // A group cached for the retiring environment cannot own a
            // physical view after its derived lease is released.
            if self
                .group3
                .as_ref()
                .is_some_and(|(ids, _)| ids[3] != pending.baked.id)
            {
                self.group3 = None;
            }
            self.environment = Some(pending.baked);
            state.failure = None;
            state.waiting_budget = None;
        }
    }

    pub(in crate::renderer) fn retry_cooked_bake(&mut self, scene: &Scene) -> bool {
        let Some(state) = &mut self.cooked_environment else {
            return false;
        };
        let (Some(stamp), Some(cost)) = (state.failure, state.waiting_budget) else {
            return false;
        };
        let target = scene.id() == stamp.scene
            && scene.environment().is_some_and(|env| {
                env.source == EnvironmentSource::Equirect(stamp.handle)
                    && env.cube_size == stamp.extent
                    && (env.skybox || env.intensity > 0.0)
            })
            && scene
                .cooked_texture(stamp.handle)
                .is_some_and(|binding| binding.revision == stamp.revision);
        if !target {
            state.waiting_budget = None;
            return false;
        }
        let available = self
            .streaming
            .as_ref()
            .is_some_and(|streaming| streaming.can_retry_cooked_bake(cost, self.device_generation));
        if available {
            state.waiting_budget = None;
        }
        available
    }

    pub(super) fn prepare_cooked_environment(
        &mut self,
        device: &wgpu::Device,
        scene: &Scene,
        environment: &Environment,
        uploads: &mut UploadQueue,
        stats: &mut RenderStats,
        readback: bool,
    ) -> Result<Option<wgpu::CommandEncoder>, RenderError> {
        let EnvironmentSource::Equirect(handle) = environment.source else {
            return Ok(None);
        };
        let Some(binding) = scene.cooked_texture(handle) else {
            return Ok(None);
        };
        let metadata = &binding.asset.manifest().textures[binding.index as usize];
        if !environment.skybox && (environment.intensity <= 0.0 || self.draws.is_empty()) {
            return Ok(None);
        }
        let mut stamp = BakeFailure {
            scene: scene.id(),
            handle,
            revision: binding.revision,
            extent: environment.cube_size,
            epoch: None,
        };
        let coefficients = metadata
            .environment_sh
            .filter(|values| values.iter().flatten().all(|v| v.is_finite()));
        let Some(coefficients) =
            coefficients.filter(|_| metadata.role == TextureRole::EnvironmentHdr)
        else {
            self.note_cooked_bake_failure(
                stamp,
                unavailable("cooked HDR environment requires finite precomputed irradiance"),
            );
            return Ok(None);
        };
        let Some(sampled) = self.sampled_view(handle) else {
            return Ok(None);
        };
        stamp.epoch = Some(sampled.epoch);
        let Some(input) = CookedSource::capture(scene, handle, sampled, coefficients) else {
            return Ok(None);
        };
        if self.environment.as_ref().is_some_and(|baked| {
            baked.cube_size == environment.cube_size
                && matches!(&baked.source, SourceKey::Cooked(key) if **key == input.key)
        }) {
            return Ok(None);
        }
        let stride = SLOT.max(u64::from(
            device.limits().min_uniform_buffer_offset_alignment,
        ));
        let plan = BakePlan::new(device, environment, input.dimensions[0], stride);
        let shapes = [plan.env, plan.specular];
        let bytes = plan.uniform_size();
        if bytes > device.limits().max_buffer_size || bytes > u64::from(u32::MAX) {
            self.note_cooked_bake_failure(
                stamp,
                unavailable("cooked HDR uniform size exceeds device limits"),
            );
            return Ok(None);
        }
        let Some(streaming) = &mut self.streaming else {
            return Ok(None);
        };
        let reads = BakeFrameReads {
            depth_draws: self
                .draws
                .iter()
                .filter(|draw| draw.prepass.is_some())
                .count(),
            color_draws: self.draws.len(),
            sky: environment.skybox,
            readback,
        };
        let (frame, allocations) =
            match streaming.reserve_cooked_bake(&input.pin, shapes, bytes, reads) {
                Ok(reservation) => reservation,
                Err(error) => {
                    self.note_cooked_bake_failure(
                        stamp,
                        unavailable(format!("cooked HDR bake admission: {error}")),
                    );
                    if matches!(error, SessionError::Budget(_)) {
                        self.cooked_environment
                            .get_or_insert_default()
                            .waiting_budget = bake_staging_cost(shapes, bytes);
                    }
                    return Ok(None);
                }
            };
        let Some(core) = &self.core else {
            return Ok(None);
        };
        let ibl = self
            .ibl
            .get_or_insert_with(|| IblResources::new(device, uploads, &core.frame_layout));
        // Prepare fallible native objects before mutating the active receipt.
        let (resources, error) = crate::scope::capture(device, || {
            let textures = plan.create_cubes(device);
            let params = create_buffer(
                device,
                "cooked HDR uniforms",
                bytes,
                wgpu::BufferUsages::UNIFORM,
            );
            (textures, params)
        });
        if let Some(message) = error {
            self.note_cooked_bake_failure(stamp, unavailable(message));
            return Ok(None);
        }
        let (textures, params) = resources;
        let uniforms = plan.pack_uniforms()?;
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("engine cooked HDR frame"),
        });
        // The converter cache borrows IBL only while it creates the private pipeline.
        // The encoded references then borrow the cache immutably with the ordinary pipelines.
        if let Err(error) = ibl.cooked_conversion(device, input.key.encoding) {
            self.note_cooked_bake_failure(stamp, error);
            return Ok(None);
        }
        let convert = ibl
            .prepared_conversion(input.key.encoding.sampling)
            .ok_or_else(|| unavailable("cooked HDR converter was not prepared"))?;
        let (baked, error) = crate::scope::capture(device, || {
            streaming.encode_texture_copies(&mut encoder);
            ibl.encode_bake(
                device,
                &mut encoder,
                BakeInput {
                    source: SourceKey::Cooked(Box::new(input.key)),
                    sh: input.sh,
                    source_view: Some(&input.view),
                    plan,
                    textures,
                    params: &params,
                    cooked: Some(convert),
                    cube_size: environment.cube_size,
                },
                None,
            )
        });
        if let Some(message) = error {
            drop(encoder);
            self.note_cooked_bake_failure(stamp, unavailable(message));
            return Ok(None);
        }
        let Some(mut baked) = baked else {
            return Ok(None);
        };
        let [env, specular, allocation] = allocations;
        let cubes = BakeCubes {
            environment: env
                .retain_unstaged(baked._textures[0].clone())
                .map_err(stream_error)?,
            specular: specular
                .retain_unstaged(baked._textures[1].clone())
                .map_err(stream_error)?,
            shapes,
        };
        baked.cubes = Some(Box::new(cubes));
        let Some(cubes) = baked.cubes.as_deref() else {
            return Err(stream_error(SessionError::FrameState));
        };
        let Some(batch) = &self.pending else {
            return Err(stream_error(SessionError::FrameState));
        };
        let recorded = streaming.record_cooked_bake(
            &input.pin,
            cubes,
            BakeUniforms {
                allocation,
                buffer: params,
                bytes: uniforms,
                face_stride: stride,
            },
            batch.ticket.clone(),
            uploads,
        );
        let after = match recorded {
            Ok(pass) => pass,
            Err(error) => {
                drop(encoder);
                return Err(stream_error(error));
            }
        };
        self.next_group3_id = self
            .next_group3_id
            .checked_add(1)
            .ok_or_else(|| stream_error(SessionError::IdentityExhausted))?;
        baked.id = self.next_group3_id;
        self.cooked_environment.get_or_insert_default().pending = Some(PendingBake {
            baked,
            frame,
            after,
        });
        stats.environment_bakes += 1;
        Ok(Some(encoder))
    }

    fn note_cooked_bake_failure(&mut self, stamp: BakeFailure, error: RenderError) {
        let previous = self
            .cooked_environment
            .get_or_insert_default()
            .failure
            .replace(stamp);
        if previous != Some(stamp) {
            self.record(error);
        }
    }
}

fn stream_error(error: SessionError) -> RenderError {
    unavailable(format!("cooked HDR bake recording: {error}"))
}

#[cfg(test)]
mod tests;
