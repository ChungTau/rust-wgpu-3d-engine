//! Physical products and receipt registration for the optional visibility passes.

use crate::streaming::session::PositionPin;

use std::sync::Arc;

use crate::error::RenderError;
use crate::streaming::session::{
    Access, AspectMask, ClusterBufferCost, ClusterCost, ExecutionLane, FrameId, GeometryCandidate,
    PassId, PendingResource, Phase, ResidentLease, ResourceDescriptor, ResourceRange,
    ResourceShape, ResourceUse, SessionError, Usage,
};
use crate::upload::{Batch, UploadQueue};
use crate::visibility::VisibilityReason;

use super::frames::{Recording, StagedUpload, UploadBinding};
use super::{PassPins, Streaming, stream_error};

const MAX_INPUT_BYTES: u64 = 1 << 20;

#[derive(Clone, Copy)]
pub(in crate::renderer) struct Size {
    pub(in crate::renderer) extent: [u32; 2],
    pub(in crate::renderer) table_bytes: u64,
    pub(in crate::renderer) sequence_words: u32,
    pub(in crate::renderer) diagnostic: bool,
}

impl Size {
    pub(in crate::renderer) fn diagnostic_bytes(self) -> Option<u64> {
        self.diagnostic
            .then(|| DiagnosticLayout::new(self.extent))?
            .map(|layout| layout.bytes)
    }

    fn layout(self, limits: &wgpu::Limits) -> Result<Layout, VisibilityReason> {
        let [width, height] = self.extent;
        if self.diagnostic && !cfg!(test) {
            return Err(VisibilityReason::UnsupportedFrame);
        }
        if width == 0
            || height == 0
            || width.max(height) > limits.max_texture_dimension_2d
            || !self.table_bytes.is_multiple_of(4)
        {
            return Err(VisibilityReason::Limit);
        }
        let pixels = u64::from(width) * u64::from(height);
        let id = pixels.checked_mul(8).ok_or(VisibilityReason::Limit)?;
        let depth = pixels.checked_mul(4).ok_or(VisibilityReason::Limit)?;
        id.checked_add(depth).ok_or(VisibilityReason::Limit)?;
        let sequence = u64::from(self.sequence_words) * 4;
        let table_limit = MAX_INPUT_BYTES
            .min(limits.max_storage_buffer_binding_size)
            .min(limits.max_buffer_size);
        if self.table_bytes == 0
            || self.table_bytes > table_limit
            || sequence == 0
            || sequence > MAX_INPUT_BYTES.min(limits.max_buffer_size)
        {
            return Err(VisibilityReason::Limit);
        }
        let diagnostic = if self.diagnostic {
            let layout = DiagnosticLayout::new(self.extent).ok_or(VisibilityReason::Limit)?;
            if layout.bytes > limits.max_buffer_size {
                return Err(VisibilityReason::Limit);
            }
            Some(layout)
        } else {
            None
        };
        Ok(Layout {
            id,
            depth,
            sequence,
            diagnostic,
        })
    }
}

struct Layout {
    id: u64,
    depth: u64,
    sequence: u64,
    diagnostic: Option<DiagnosticLayout>,
}

#[derive(Clone, Copy)]
struct DiagnosticLayout {
    id_row: u32,
    depth_row: u32,
    depth_offset: u64,
    bytes: u64,
}

impl DiagnosticLayout {
    fn new([width, height]: [u32; 2]) -> Option<Self> {
        let aligned = |bytes_per_pixel| {
            let alignment = u64::from(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
            let row = u64::from(width).checked_mul(bytes_per_pixel)?;
            u32::try_from(row.div_ceil(alignment).checked_mul(alignment)?).ok()
        };
        let id_row = aligned(8)?;
        let depth_row = aligned(4)?;
        let depth_offset = u64::from(height).checked_mul(u64::from(id_row))?;
        let bytes = u64::from(height)
            .checked_mul(u64::from(depth_row))?
            .checked_add(depth_offset)?;
        (bytes != 0).then_some(Self {
            id_row,
            depth_row,
            depth_offset,
            bytes,
        })
    }
}

pub(in crate::renderer) struct Images {
    pub(in crate::renderer) id: wgpu::TextureView,
    pub(in crate::renderer) depth: wgpu::TextureView,
    pub(in crate::renderer) id_lease: ResidentLease,
    pub(in crate::renderer) depth_lease: ResidentLease,
}

struct Diagnostic {
    layout: DiagnosticLayout,
    buffer: wgpu::Buffer,
    lease: ResidentLease,
}

pub(in crate::renderer) struct Reserved {
    pub(in crate::renderer) images: Images,
    pub(in crate::renderer) table: wgpu::Buffer,
    pub(in crate::renderer) sequence: wgpu::Buffer,
    identity: (FrameId, u64),
    size: Size,
    table_pending: PendingResource,
    sequence_pending: PendingResource,
    sequence_bytes: Vec<u8>,
    diagnostic: Option<Diagnostic>,
}

impl Reserved {
    pub(in crate::renderer) fn identity(&self) -> (FrameId, u64) {
        self.identity
    }
}

pub(in crate::renderer) struct Recorded {
    pub(in crate::renderer) images: Images,
    pub(in crate::renderer) sequence: wgpu::Buffer,
    extent: [u32; 2],
    diagnostic: Option<Diagnostic>,
}

impl Recorded {
    #[cfg(test)]
    pub(in crate::renderer) fn diagnostic(&self) -> Option<ResidentLease> {
        self.diagnostic
            .as_ref()
            .map(|diagnostic| diagnostic.lease.clone())
    }

    pub(in crate::renderer) fn encode_copy(&self, encoder: &mut wgpu::CommandEncoder) -> bool {
        let Some(copy) = &self.diagnostic else {
            return false;
        };
        let size = extent(self.extent);
        for (texture, aspect, offset, row) in [
            (
                self.images.id.texture(),
                wgpu::TextureAspect::All,
                0,
                copy.layout.id_row,
            ),
            (
                self.images.depth.texture(),
                wgpu::TextureAspect::DepthOnly,
                copy.layout.depth_offset,
                copy.layout.depth_row,
            ),
        ] {
            encoder.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &copy.buffer,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset,
                        bytes_per_row: Some(row),
                        rows_per_image: Some(size.height),
                    },
                },
                size,
            );
        }
        true
    }
}

impl Streaming {
    pub(in crate::renderer) fn set_visibility_proof(&mut self, enabled: bool) {
        if self.admission.visibility_enabled && !enabled {
            self.session.discard_visibility_proof();
        }
        self.admission.visibility_enabled = enabled;
    }

    pub(in crate::renderer) fn prune_visibility_proof(&mut self) {
        if self.admission.visibility_enabled {
            self.session.prune_visibility_proof();
        }
    }

    pub(in crate::renderer) fn visibility_positions(
        &self,
        page: &GeometryCandidate,
    ) -> Option<PositionPin> {
        self.session.visibility_positions(page)
    }

    pub(in crate::renderer) fn reserve_visibility(
        &mut self,
        device: &wgpu::Device,
        size: Size,
    ) -> Result<Reserved, VisibilityReason> {
        let layout = size.layout(&device.limits())?;
        let recording = self.recording.as_ref().ok_or(VisibilityReason::NoSession)?;
        let identity = (
            recording.frame.id(),
            recording.frame.attempt().map_err(reason)?,
        );
        recording.check_visibility(size, layout.sequence, layout.diagnostic.is_some())?;
        let image_usage = Usage::ATTACHMENT | Usage::SAMPLED;
        let texture_usage =
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
        let (image_usage, texture_usage) = if layout.diagnostic.is_some() {
            (
                image_usage | Usage::COPY_SRC,
                texture_usage | wgpu::TextureUsages::COPY_SRC,
            )
        } else {
            (image_usage, texture_usage)
        };
        let image = |gpu_bytes, aspects| ClusterBufferCost {
            descriptor: ResourceDescriptor {
                shape: ResourceShape::Texture {
                    mips: 1,
                    layers: 1,
                    aspects,
                },
                gpu_bytes,
                usages: image_usage,
            },
            staging: 0,
            cpu: 0,
        };
        let buffer = |bytes, usages, staged| ClusterBufferCost {
            descriptor: ResourceDescriptor::buffer(bytes, usages),
            staging: if staged { bytes } else { 0 },
            cpu: bytes,
        };
        let cost = ClusterCost {
            buffers: [
                Some(image(layout.id, AspectMask::COLOR)),
                Some(image(layout.depth, AspectMask::DEPTH)),
                Some(buffer(
                    size.table_bytes,
                    Usage::COPY_DST | Usage::STORAGE,
                    true,
                )),
                Some(buffer(
                    layout.sequence,
                    Usage::COPY_DST | Usage::INDEX | Usage::VERTEX,
                    true,
                )),
                layout
                    .diagnostic
                    .map(|copy| buffer(copy.bytes, Usage::COPY_DST, false)),
            ],
        };
        let reservation = self
            .session
            .reserve_visibility_resources(identity.0.device_generation, cost)
            .map_err(reason)?;
        let [
            Some(id_pending),
            Some(depth_pending),
            Some(table_pending),
            Some(sequence_pending),
            readback,
        ] = reservation.buffers
        else {
            return Err(VisibilityReason::Stale);
        };
        let mut sequence_bytes = Vec::new();
        let len = usize::try_from(layout.sequence).map_err(|_| VisibilityReason::Limit)?;
        sequence_bytes
            .try_reserve_exact(len)
            .map_err(|_| VisibilityReason::Budget)?;
        if sequence_bytes.capacity() > len {
            return Err(VisibilityReason::Budget);
        }
        for index in 0..size.sequence_words {
            sequence_bytes.extend_from_slice(&index.to_le_bytes());
        }

        let (made, error) = crate::scope::capture(device, || {
            let make_image = |label, format| {
                device.create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: extent(size.extent),
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    texture_binding_view_dimension: Some(wgpu::TextureViewDimension::D2),
                    format,
                    usage: texture_usage,
                    view_formats: &[],
                })
            };
            let id_texture = make_image("visibility ID", wgpu::TextureFormat::Rg32Uint);
            let depth_texture = make_image("visibility depth", wgpu::TextureFormat::Depth32Float);
            let id = id_texture.create_view(&Default::default());
            let depth = depth_texture.create_view(&Default::default());
            let table = make_buffer(
                device,
                "visibility table",
                size.table_bytes,
                wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::STORAGE,
            );
            let sequence = make_buffer(
                device,
                "visibility sequence",
                layout.sequence,
                wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::INDEX
                    | wgpu::BufferUsages::VERTEX,
            );
            let diagnostic = layout.diagnostic.map(|copy| {
                make_buffer(
                    device,
                    "visibility diagnostic",
                    copy.bytes,
                    wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                )
            });
            (
                id_texture,
                depth_texture,
                id,
                depth,
                table,
                sequence,
                diagnostic,
            )
        });
        if error.is_some() {
            return Err(VisibilityReason::Budget);
        }
        let (id_texture, depth_texture, id, depth, table, sequence, diagnostic) = made;
        let images = Images {
            id,
            depth,
            id_lease: id_pending.retain_unstaged(id_texture).map_err(reason)?,
            depth_lease: depth_pending
                .retain_unstaged(depth_texture)
                .map_err(reason)?,
        };
        let diagnostic = match (layout.diagnostic, readback, diagnostic) {
            (Some(layout), Some(pending), Some(buffer)) => Some(Diagnostic {
                layout,
                lease: pending.retain_unstaged(buffer.clone()).map_err(reason)?,
                buffer,
            }),
            (None, None, None) => None,
            _ => return Err(VisibilityReason::Stale),
        };
        Ok(Reserved {
            images,
            table,
            sequence,
            identity,
            size,
            table_pending,
            sequence_pending,
            sequence_bytes,
            diagnostic,
        })
    }

    pub(in crate::renderer) fn commit_visibility(
        &mut self,
        uploads: &mut UploadQueue,
        batch: &Arc<Batch>,
        reserved: Reserved,
        table: Vec<u8>,
        pins: &PassPins,
    ) -> Result<Recorded, RenderError> {
        let cut = self
            .geometry_runtime()
            .ok_or_else(|| stream_error(SessionError::StaleTarget))?
            .cut()
            .epoch();
        let recording = self
            .recording
            .as_mut()
            .ok_or_else(|| stream_error(SessionError::FrameState))?;
        recording
            .commit_visibility(uploads, batch, reserved, table, pins, cut)
            .map_err(stream_error)
    }
}

impl Recording {
    fn check_visibility(
        &self,
        size: Size,
        sequence: u64,
        diagnostic: bool,
    ) -> Result<(), VisibilityReason> {
        let bytes = size
            .table_bytes
            .checked_add(sequence)
            .ok_or(VisibilityReason::Limit)?;
        if self.upload_remaining < bytes {
            return Err(VisibilityReason::Budget);
        }
        let reads = self
            .draw_footprint
            .ok_or(VisibilityReason::ReceiptCapacity)?;
        let passes = 1 + usize::from(self.upload_pass.is_none()) + usize::from(diagnostic);
        let uses = 10 + usize::from(self.cluster_draw.is_some()) + 3 * usize::from(diagnostic);
        reads.check(&self.frame, passes, uses).map_err(reason)
    }

    fn commit_visibility(
        &mut self,
        uploads: &mut UploadQueue,
        batch: &Arc<Batch>,
        reserved: Reserved,
        table_bytes: Vec<u8>,
        pins: &PassPins,
        cut: u64,
    ) -> Result<Recorded, SessionError> {
        let Reserved {
            images,
            table,
            sequence,
            identity,
            size,
            table_pending,
            sequence_pending,
            sequence_bytes,
            diagnostic,
        } = reserved;
        let [texture] = pins.textures.as_slice() else {
            return Err(SessionError::InvalidUse);
        };
        if identity != (self.frame.id(), self.frame.attempt()?)
            || table_bytes.len() as u64 != size.table_bytes
            || table_bytes.capacity() as u64 > size.table_bytes
            || !pins.buffers.is_empty()
            || !pins.color_write
            || pins.geometry_cut != Some(cut)
            || !(1..=3).contains(&pins.geometry.len())
            || self.draw_footprint.map(|reads| reads.material_reads())
                != Some((1, 1 + 2 * pins.geometry.len()))
        {
            return Err(SessionError::InvalidUse);
        }
        let selection = self
            .textures
            .get(texture)
            .ok_or(SessionError::StaleTarget)?;
        if !selection.identity.admissible() {
            return Err(SessionError::StaleTarget);
        }
        for (index, pin) in pins.geometry.iter().enumerate() {
            let lease = pin.candidate.lease();
            let allocation = lease.id();
            if allocation.owner != identity.0.owner
                || allocation.device_generation != identity.0.device_generation
                || pins.geometry[..index]
                    .iter()
                    .any(|prior| prior.candidate.lease().id() == allocation)
                || !pin.candidate.intent().current()
                || !pin.color
                || !lease.descriptor().usages.contains(Usage::STORAGE)
            {
                return Err(SessionError::InvalidResource);
            }
        }
        self.check_visibility(size, sequence_bytes.len() as u64, diagnostic.is_some())
            .map_err(|_| SessionError::Capacity)?;
        let upload = match self.upload_pass {
            Some(pass) => pass,
            None => {
                let pass = self
                    .frame
                    .add_pass(Phase::Upload, ExecutionLane::WGPU, &[])?;
                self.upload_pass = Some(pass);
                pass
            }
        };
        let table_lease = self.stage_visibility_write(
            uploads,
            batch,
            upload,
            table_pending,
            &table,
            table_bytes,
        )?;
        let sequence_lease = self.stage_visibility_write(
            uploads,
            batch,
            upload,
            sequence_pending,
            &sequence,
            sequence_bytes,
        )?;
        let identify = if let Some(cluster) = &self.cluster_draw {
            let pass = self.frame.add_pass(
                Phase::Draw,
                ExecutionLane::WGPU,
                &[upload, cluster.compute],
            )?;
            self.frame.record_use(
                pass,
                &cluster.lease,
                buffer_read(&cluster.lease, Usage::INDIRECT),
            )?;
            pass
        } else {
            self.frame
                .add_pass(Phase::Draw, ExecutionLane::WGPU, &[upload])?
        };
        for (lease, usage) in [
            (&table_lease, Usage::STORAGE),
            (&sequence_lease, Usage::INDEX),
            (&sequence_lease, Usage::VERTEX),
        ] {
            self.frame
                .record_use(identify, lease, buffer_read(lease, usage))?;
        }
        for (image, aspect) in [
            (&images.id_lease, AspectMask::COLOR),
            (&images.depth_lease, AspectMask::DEPTH),
        ] {
            self.frame.record_use(
                identify,
                image,
                texture_use(aspect, Usage::ATTACHMENT, Access::Write),
            )?;
        }
        for pin in &pins.geometry {
            let lease = pin.candidate.lease();
            self.frame
                .record_use(identify, lease, buffer_read(lease, Usage::STORAGE))?;
        }

        let resolve = self
            .frame
            .add_pass(Phase::Draw, ExecutionLane::WGPU, &[identify])?;
        self.frame.record_use(
            resolve,
            &table_lease,
            buffer_read(&table_lease, Usage::STORAGE),
        )?;
        for (image, aspect) in [
            (&images.id_lease, AspectMask::COLOR),
            (&images.depth_lease, AspectMask::DEPTH),
        ] {
            self.frame.record_use(
                resolve,
                image,
                texture_use(aspect, Usage::SAMPLED, Access::Read),
            )?;
        }
        for pin in &pins.geometry {
            self.frame
                .record_geometry_storage(resolve, &pin.candidate, true)?;
        }
        self.frame.record_geometry_cut(cut)?;
        let selection = self
            .textures
            .get_mut(texture)
            .ok_or(SessionError::StaleTarget)?;
        selection.record(&mut self.frame, resolve, true)?;
        self.drawn_textures
            .insert(*texture, selection.identity.clone());
        self.draw_passes.push(resolve);

        if let Some(copy) = &diagnostic {
            let pass = self
                .frame
                .add_pass(Phase::Copy, ExecutionLane::WGPU, &[resolve])?;
            for (image, aspect) in [
                (&images.id_lease, AspectMask::COLOR),
                (&images.depth_lease, AspectMask::DEPTH),
            ] {
                self.frame.record_use(
                    pass,
                    image,
                    texture_use(aspect, Usage::COPY_SRC, Access::Read),
                )?;
            }
            self.frame.record_use(
                pass,
                &copy.lease,
                ResourceUse::buffer(0, copy.layout.bytes, Usage::COPY_DST, Access::Write),
            )?;
        }
        Ok(Recorded {
            images,
            sequence,
            extent: size.extent,
            diagnostic,
        })
    }

    fn stage_visibility_write(
        &mut self,
        uploads: &mut UploadQueue,
        batch: &Arc<Batch>,
        upload: PassId,
        pending: PendingResource,
        buffer: &wgpu::Buffer,
        bytes: Vec<u8>,
    ) -> Result<ResidentLease, SessionError> {
        let size = bytes.len() as u64;
        let remaining = self
            .upload_remaining
            .checked_sub(size)
            .ok_or(SessionError::Capacity)?;
        let staging = pending.staging_hold().ok_or(SessionError::FrameState)?;
        let lease = self.frame.stage_resource(
            upload,
            pending,
            buffer.clone(),
            ResourceRange::Buffer { offset: 0, size },
        )?;
        let guard = uploads.stage_stream_buffer(buffer, bytes, lease.clone(), staging);
        self.uploads.push(StagedUpload {
            binding: UploadBinding::ClusterInput(lease.id()),
            draw: false,
            guard: Some(guard),
            batch: batch.clone(),
        });
        self.upload_remaining = remaining;
        Ok(lease)
    }
}

fn extent([width, height]: [u32; 2]) -> wgpu::Extent3d {
    wgpu::Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    }
}

fn make_buffer(
    device: &wgpu::Device,
    label: &str,
    size: u64,
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage,
        mapped_at_creation: false,
    })
}

fn buffer_read(lease: &ResidentLease, usage: Usage) -> ResourceUse {
    ResourceUse::buffer(0, lease.bytes(), usage, Access::Read)
}

fn texture_use(aspects: AspectMask, usage: Usage, access: Access) -> ResourceUse {
    ResourceUse {
        range: ResourceRange::Texture {
            base_mip: 0,
            mip_count: 1,
            base_layer: 0,
            layer_count: 1,
            aspects,
        },
        usage,
        access,
    }
}

fn reason(error: SessionError) -> VisibilityReason {
    match error {
        SessionError::Capacity => VisibilityReason::ReceiptCapacity,
        SessionError::Budget(_) => VisibilityReason::Budget,
        SessionError::TooLarge => VisibilityReason::Limit,
        _ => VisibilityReason::Stale,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn odd_visibility_diagnostic_extent_uses_two_checked_padded_planes() {
        let size = Size {
            extent: [65, 7],
            table_bytes: 176,
            sequence_words: 3,
            diagnostic: true,
        };
        let layout = size.layout(&wgpu::Limits::default()).unwrap();
        assert_eq!(layout.id, 65 * 7 * 8);
        assert_eq!(layout.depth, 65 * 7 * 4);
        assert_eq!(layout.sequence, 12);
        let copy = layout.diagnostic.unwrap();
        assert_eq!(copy.id_row, 768);
        assert_eq!(copy.depth_row, 512);
        assert_eq!(copy.depth_offset, 7 * 768);
        assert_eq!(size.diagnostic_bytes(), Some(7 * (768 + 512)));
        assert!(matches!(
            size.layout(&wgpu::Limits {
                max_buffer_size: copy.bytes - 1,
                ..wgpu::Limits::default()
            }),
            Err(VisibilityReason::Limit)
        ));
        assert!(matches!(
            (Size {
                sequence_words: 0,
                ..size
            })
            .layout(&wgpu::Limits::default()),
            Err(VisibilityReason::Limit)
        ));
        assert!(DiagnosticLayout::new([u32::MAX, u32::MAX]).is_none());
    }
}
