//! Resource receipts for real IBL bake passes and their rendering consumers.

use super::super::frames::{StagedUpload, UploadBinding};
use super::super::{Recording, Streaming};
use super::TexturePin;
use crate::streaming::Cost;
use crate::streaming::session::{
    Access, AspectMask, ExecutionLane, FrameId, FrameUses, PassId, PendingResource, Phase,
    ResidentLease, ResourceDescriptor, ResourceRange, ResourceShape, ResourceUse, SessionError,
    Usage,
};
use crate::upload::{Batch, UploadQueue};
use std::sync::Arc;

#[derive(Clone, Copy)]
pub(in crate::renderer) struct CubeShape {
    pub(in crate::renderer) size: u32,
    pub(in crate::renderer) mips: u32,
}

impl CubeShape {
    fn descriptor(self) -> Result<ResourceDescriptor, SessionError> {
        let gpu_bytes = (0..self.mips)
            .try_fold(0u64, |sum, mip| {
                let size = u64::from((self.size >> mip).max(1));
                sum.checked_add(size.checked_mul(size)?.checked_mul(6 * 8)?)
            })
            .ok_or(SessionError::TooLarge)?;
        Ok(ResourceDescriptor {
            shape: ResourceShape::Texture {
                mips: self.mips,
                layers: 6,
                aspects: AspectMask::COLOR,
            },
            gpu_bytes,
            usages: Usage::ATTACHMENT | Usage::SAMPLED,
        })
    }
}

pub(in crate::renderer) struct BakeCubes {
    pub(in crate::renderer) environment: ResidentLease,
    pub(in crate::renderer) specular: ResidentLease,
    pub(in crate::renderer) shapes: [CubeShape; 2],
}

pub(in crate::renderer) struct EnvironmentRead<'a> {
    pub(in crate::renderer) after: Option<PassId>,
    pub(in crate::renderer) cubes: &'a BakeCubes,
    pub(in crate::renderer) sky: bool,
    pub(in crate::renderer) specular: bool,
}

impl EnvironmentRead<'_> {
    pub(in crate::renderer::streaming) fn record(
        self,
        frame: &mut FrameUses,
        pass: PassId,
    ) -> Result<(), SessionError> {
        if self.sky {
            frame.record_use(
                pass,
                &self.cubes.environment,
                sample(0, self.cubes.shapes[0].mips),
            )?;
        }
        if self.specular {
            frame.record_use(
                pass,
                &self.cubes.specular,
                sample(0, self.cubes.shapes[1].mips),
            )?;
        }
        Ok(())
    }
}

fn sample(base_mip: u32, mip_count: u32) -> ResourceUse {
    cube_use(base_mip, mip_count, Usage::SAMPLED, Access::Read)
}

fn cube_use(base_mip: u32, mip_count: u32, usage: Usage, access: Access) -> ResourceUse {
    ResourceUse {
        range: ResourceRange::Texture {
            base_mip,
            mip_count,
            base_layer: 0,
            layer_count: 6,
            aspects: AspectMask::COLOR,
        },
        usage,
        access,
    }
}

pub(in crate::renderer) struct BakeFrameReads {
    pub(in crate::renderer) depth_draws: usize,
    pub(in crate::renderer) color_draws: usize,
    pub(in crate::renderer) sky: bool,
    pub(in crate::renderer) readback: bool,
}

pub(in crate::renderer) fn bake_staging_cost(shapes: [CubeShape; 2], bytes: u64) -> Option<Cost> {
    Some(Cost {
        gpu: shapes[0]
            .descriptor()
            .ok()?
            .gpu_bytes
            .checked_add(shapes[1].descriptor().ok()?.gpu_bytes)?
            .checked_add(bytes)?,
        staging: bytes.checked_mul(2)?,
        slots: 3,
        ..Cost::default()
    })
}

pub(in crate::renderer) struct BakeUniforms {
    pub(in crate::renderer) allocation: PendingResource,
    pub(in crate::renderer) buffer: wgpu::Buffer,
    pub(in crate::renderer) bytes: Vec<u8>,
    pub(in crate::renderer) face_stride: u64,
}

impl Streaming {
    pub(in crate::renderer) fn revoke_pending_bake(&mut self) {
        if let Some(pending) = &mut self.pending {
            pending.cancel_uploads();
        }
    }

    pub(in crate::renderer) fn can_retry_cooked_bake(&self, cost: Cost, generation: u64) -> bool {
        self.session.bake_resources_fit(cost) && self.session.texture_frame_available(generation)
    }

    pub(in crate::renderer) fn reserve_cooked_bake(
        &mut self,
        pin: &TexturePin,
        shapes: [CubeShape; 2],
        uniform_bytes: u64,
        frame_reads: BakeFrameReads,
    ) -> Result<(FrameId, [PendingResource; 3]), SessionError> {
        let recording = self.recording.as_ref().ok_or(SessionError::FrameState)?;
        recording.check_source(pin)?;
        let count = (shapes[0].mips + shapes[1].mips) as usize;
        let possible_uses = |draws: usize| {
            recording.selected_count().min(draws.saturating_mul(4))
                + recording.textures.len().min(draws.saturating_mul(5))
        };
        let environment = usize::from(frame_reads.sky)
            + usize::from(frame_reads.sky || frame_reads.color_draws > 0);
        let (draw_passes, draw_uses) = if let Some(footprint) = recording.draw_footprint {
            footprint.with_environment(environment).material_reads()
        } else {
            // The fast path reserved up to two depth phases. Each rebinds
            // the material ranges, even when it issues indirect draws.
            let depth_uses = possible_uses(frame_reads.depth_draws);
            let main_uses = possible_uses(frame_reads.color_draws) + environment;
            (
                2 * usize::from(depth_uses > 0) + usize::from(main_uses > 0),
                2 * depth_uses + main_uses,
            )
        };
        let readback = usize::from(frame_reads.readback);
        // Each bake level reads its source and uniform range, and writes a
        // six-layer range. Leave room for the same frame's consumers.
        recording.frame.check_capacity(
            count + usize::from(recording.upload_pass.is_none()) + draw_passes + readback,
            3 * count + 1 + draw_uses + readback,
        )?;
        if uniform_bytes > recording.upload_remaining {
            return Err(SessionError::Capacity);
        }
        let frame = recording.frame.id();
        let staging = uniform_bytes.checked_mul(2).ok_or(SessionError::TooLarge)?;
        let allocations = self.session.reserve_bake_resources(
            pin.lease.key(),
            frame.device_generation,
            [
                (shapes[0].descriptor()?, 0),
                (shapes[1].descriptor()?, 0),
                (
                    ResourceDescriptor::buffer(uniform_bytes, Usage::UNIFORM | Usage::COPY_DST),
                    staging,
                ),
            ],
        )?;
        Ok((frame, allocations))
    }

    pub(in crate::renderer) fn record_cooked_bake(
        &mut self,
        source: &TexturePin,
        cubes: &BakeCubes,
        uniforms: BakeUniforms,
        batch: Arc<Batch>,
        uploads: &mut UploadQueue,
    ) -> Result<PassId, SessionError> {
        self.recording
            .as_mut()
            .ok_or(SessionError::FrameState)?
            .record_bake(source, cubes, uniforms, batch, uploads)
    }
}

impl Recording {
    fn check_source(&self, pin: &TexturePin) -> Result<(), SessionError> {
        self.textures
            .get(&pin.handle)
            .filter(|source| {
                source.identity.id == pin.lease.id()
                    && source.identity.epoch == pin.epoch
                    && source.identity.admissible()
            })
            .map(|_| ())
            .ok_or(SessionError::StaleTarget)
    }

    fn record_bake(
        &mut self,
        pin: &TexturePin,
        cubes: &BakeCubes,
        uniforms: BakeUniforms,
        batch: Arc<Batch>,
        uploads: &mut UploadQueue,
    ) -> Result<PassId, SessionError> {
        self.check_source(pin)?;
        let BakeUniforms {
            allocation,
            buffer,
            bytes,
            face_stride,
        } = uniforms;
        let staging = allocation.staging_hold().ok_or(SessionError::FrameState)?;
        let upload = if let Some(pass) = self.upload_pass {
            pass
        } else {
            let pass = self
                .frame
                .add_pass(Phase::Upload, ExecutionLane::WGPU, &[])?;
            self.upload_pass = Some(pass);
            pass
        };
        let size = bytes.len() as u64;
        let params = self.frame.stage_resource(
            upload,
            allocation,
            buffer.clone(),
            ResourceRange::Buffer { offset: 0, size },
        )?;
        let guard = uploads.stage_stream_buffer(&buffer, bytes, params.clone(), staging);
        self.uploads.push(StagedUpload {
            binding: UploadBinding::BakeUniform(params.id()),
            draw: false,
            guard: Some(guard),
            batch,
        });
        self.upload_remaining = self.upload_remaining.saturating_sub(size);
        let group_stride = 6 * face_stride;
        let [environment, specular] = cubes.shapes;
        let mut tail = upload;
        let mut uniform_offset = 0;
        let mut add_pass = |frame: &mut FrameUses| -> Result<PassId, SessionError> {
            let pass = frame.add_pass(Phase::Draw, ExecutionLane::WGPU, &[tail])?;
            frame.record_use(
                pass,
                &params,
                ResourceUse::buffer(uniform_offset, group_stride, Usage::UNIFORM, Access::Read),
            )?;
            tail = pass;
            uniform_offset += group_stride;
            Ok(pass)
        };
        for mip in 0..environment.mips {
            let pass = add_pass(&mut self.frame)?;
            if mip == 0 {
                let source = self
                    .textures
                    .get_mut(&pin.handle)
                    .ok_or(SessionError::StaleTarget)?;
                source.record(&mut self.frame, pass, false)?;
                // The caller records a bake only for an environment consumed by
                // this frame's main pass. Acceptance acknowledges this source.
                self.frame.mark_visible(pass, &source.lease)?;
                self.drawn_textures
                    .insert(pin.handle, source.identity.clone());
            } else {
                self.frame
                    .record_use(pass, &cubes.environment, sample(mip - 1, 1))?;
            }
            self.frame.record_use(
                pass,
                &cubes.environment,
                cube_use(mip, 1, Usage::ATTACHMENT, Access::Write),
            )?;
        }
        for mip in 0..specular.mips {
            let pass = add_pass(&mut self.frame)?;
            self.frame
                .record_use(pass, &cubes.environment, sample(0, environment.mips))?;
            self.frame.record_use(
                pass,
                &cubes.specular,
                cube_use(mip, 1, Usage::ATTACHMENT, Access::Write),
            )?;
        }
        Ok(tail)
    }
}
