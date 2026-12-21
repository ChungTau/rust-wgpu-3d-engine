//! Native payloads are sampled only after their complete physical allocation is initialized.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use super::{SampledView, TexturePin};
use crate::handle::TextureHandle;
use crate::streaming::codec::NativeEncoding;
use crate::streaming::session::{
    Access, AllocationId, AspectMask, PassId, ResidentLease, ResourceRange, ResourceUse,
    SessionError, TextureIntent, Usage,
};
use crate::streaming::texture::TextureRuntime;

const USAGES: wgpu::TextureUsages =
    wgpu::TextureUsages::COPY_DST.union(wgpu::TextureUsages::TEXTURE_BINDING);

pub(in crate::renderer) struct PhysicalTexture {
    view: wgpu::TextureView,
    pub(in crate::renderer) texture: wgpu::Texture,
}

impl PhysicalTexture {
    pub(in crate::renderer) fn create(
        device: &wgpu::Device,
        intent: &TextureIntent,
    ) -> Option<Self> {
        let format = native_encoding(intent)?.format.wgpu_format()?;
        let [width, height] = intent.dimensions();
        if width > device.limits().max_texture_dimension_2d
            || height > device.limits().max_texture_dimension_2d
            || !device.features().contains(format.required_features())
        {
            return None;
        }

        let size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let mut usages = USAGES;
        if intent.copy_src() {
            usages |= wgpu::TextureUsages::COPY_SRC;
        }
        let (resource, error) = crate::scope::capture(device, || {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("cooked physical mip chain"),
                size,
                mip_level_count: intent.mips(),
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: usages,
                view_formats: &[],
                texture_binding_view_dimension: Some(wgpu::TextureViewDimension::D2),
            });
            let view = texture.create_view(&wgpu::TextureViewDescriptor {
                label: Some("cooked canonical sampled view"),
                usage: Some(wgpu::TextureUsages::TEXTURE_BINDING),
                ..Default::default()
            });
            Self { view, texture }
        });
        let texture = &resource.texture;
        (error.is_none()
            && texture.size() == size
            && texture.format() == format
            && texture.dimension() == wgpu::TextureDimension::D2
            && texture.sample_count() == 1
            && texture.mip_level_count() == intent.mips()
            && texture.usage() == usages)
            .then_some(resource)
    }
}

// Only the typed native representation may enter this upload and view path.
fn native_encoding(intent: &TextureIntent) -> Option<NativeEncoding> {
    intent.encoding().validate_native().ok()
}

#[derive(Clone)]
pub(in crate::renderer) struct TextureIdentity {
    pub(in crate::renderer) intent: Arc<TextureIntent>,
    pub(in crate::renderer) id: AllocationId,
    pub(in crate::renderer) epoch: u64,
    pub(in crate::renderer) draw_gate: Option<Arc<AtomicBool>>,
}

impl TextureIdentity {
    pub(in crate::renderer) fn admissible(&self) -> bool {
        self.intent.current()
            && self
                .draw_gate
                .as_ref()
                .is_none_or(|gate| gate.load(Ordering::Acquire))
    }

    pub(in crate::renderer) fn current(&self, runtime: &TextureRuntime) -> bool {
        if !self.admissible() {
            return false;
        }
        if self.draw_gate.is_none() {
            return runtime.proposal_current(&self.intent);
        }
        runtime
            .resident(super::texture_handle(&self.intent))
            .is_some_and(|resident| {
                Arc::ptr_eq(&self.intent, &resident.intent)
                    && self.id == resident.lease.id()
                    && self.epoch == resident.epoch
            })
    }
}

pub(in crate::renderer) struct TextureSelection {
    pub(in crate::renderer) identity: TextureIdentity,
    pub(in crate::renderer) lease: ResidentLease,
    queued: bool,
    color_queued: bool,
}

impl TextureSelection {
    pub(in crate::renderer) fn new(
        intent: Arc<TextureIntent>,
        lease: ResidentLease,
        epoch: u64,
        draw_gate: Option<Arc<AtomicBool>>,
    ) -> Self {
        Self {
            identity: TextureIdentity {
                intent,
                id: lease.id(),
                epoch,
                draw_gate,
            },
            lease,
            queued: false,
            color_queued: false,
        }
    }

    pub(in crate::renderer) fn sampled_view(&self) -> Option<SampledView<'_>> {
        let intent = &self.identity.intent;
        let lease = &self.lease;
        let physical = lease.downcast_resource::<PhysicalTexture>()?;
        Some(SampledView {
            view: &physical.view,
            lease,
            epoch: self.identity.epoch,
            encoding: native_encoding(intent)?,
            base: intent.key().key.part,
            dimensions: intent.dimensions(),
        })
    }

    pub(in crate::renderer) fn record_pin(
        &mut self,
        used: &mut Vec<TextureHandle>,
        pin: &TexturePin,
        color_write: bool,
    ) -> Result<(), SessionError> {
        if !self.identity.admissible()
            || self.identity.id != pin.lease.id()
            || self.identity.epoch != pin.epoch
            || super::texture_handle(&self.identity.intent) != pin.handle
        {
            return Err(SessionError::StaleTarget);
        }
        self.color_queued |= color_write;
        if !self.queued {
            used.push(pin.handle);
            self.queued = true;
        }
        Ok(())
    }

    pub(in crate::renderer) fn take_use(&mut self) -> ResourceUse {
        self.queued = false;
        ResourceUse {
            range: ResourceRange::Texture {
                base_mip: 0,
                mip_count: self.identity.intent.mips(),
                base_layer: 0,
                layer_count: 1,
                aspects: AspectMask::COLOR,
            },
            usage: Usage::SAMPLED,
            access: Access::Read,
        }
    }

    pub(in crate::renderer) fn record(
        &mut self,
        frame: &mut crate::streaming::session::FrameUses,
        pass: PassId,
        main_color: bool,
    ) -> Result<(), SessionError> {
        let usage = self.take_use();
        let color = std::mem::take(&mut self.color_queued);
        frame.record_use(pass, &self.lease, usage)?;
        frame.guard_texture_read(pass, &self.lease, &self.identity.intent)?;
        if main_color && color {
            frame.mark_visible(pass, &self.lease)?;
        }
        Ok(())
    }
}
