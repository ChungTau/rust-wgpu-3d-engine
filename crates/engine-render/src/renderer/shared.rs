//! Device-wide objects shared by every frame (bind group layouts, the frame
//! globals buffer, the default texture and sampler, the default-attribute
//! and instance buffers), created lazily by the first encode.

use std::sync::OnceLock;

use super::Renderer;
use crate::handle::NodeHandle;
use crate::pipeline::{self, DEFAULT_ATTRIBUTE_BYTES, MaterialLayout};
use crate::texture::SamplerDesc;
use crate::uniforms::INSTANCE_STRIDE;
use crate::upload::UploadQueue;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct InstanceUploadKey {
    pub(super) scene: u64,
    pub(super) revision: u64,
    pub(super) node: NodeHandle,
    pub(super) count: u32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum InstanceUpload {
    /// The last successful encode staged the records in its pending batch.
    Staged(InstanceUploadKey),
    /// The batch flushed its writes to the device queue.
    Resident(InstanceUploadKey),
}

pub(super) struct Core {
    pub(super) frame_layout: wgpu::BindGroupLayout,
    pub(super) material_layout: wgpu::BindGroupLayout,
    unlit_material_layout: OnceLock<wgpu::BindGroupLayout>,
    /// `@group(3)`: the shadow map and its comparison sampler.
    pub(super) shadow_layout: wgpu::BindGroupLayout,
    pub(super) shadow_sampler: wgpu::Sampler,
    /// `@group(3)` placeholders: a 1×1 shadow map, a black environment cube
    /// and a 1×1 BRDF table, and the environment's sampler.
    pub(super) shadow_placeholder: wgpu::TextureView,
    pub(super) environment_placeholders: (wgpu::TextureView, wgpu::TextureView),
    pub(super) environment_sampler: wgpu::Sampler,
    /// `@group(3)` placeholders of tiled lighting: a 1×1 tile texture and
    /// a block of no lights.
    pub(super) light_grid_placeholder: wgpu::TextureView,
    pub(super) tiled_lights_placeholder: wgpu::Buffer,
    pub(super) frame_buffer: wgpu::Buffer,
    pub(super) frame_group: wgpu::BindGroup,
    pub(super) white_view: wgpu::TextureView,
    pub(super) default_sampler: wgpu::Sampler,
    pub(super) defaults_buffer: wgpu::Buffer,
    pub(super) instances: wgpu::Buffer,
    pub(super) instance_capacity: u64,
    /// Applies only to this allocation of `instances`.
    pub(super) instance_upload: Option<InstanceUpload>,
    pub(super) unlit_table: super::materials::unlit_table::Table,
}

impl Core {
    pub(super) fn unlit_material_layout(&self, device: &wgpu::Device) -> &wgpu::BindGroupLayout {
        self.unlit_material_layout
            .get_or_init(|| pipeline::create_material_layout(device, MaterialLayout::UnlitFiltered))
    }
}

pub(super) const INITIAL_INSTANCE_CAPACITY: u64 = 64 * INSTANCE_STRIDE;

pub(super) const fn core_gpu_bytes() -> u64 {
    // Buffer sizes already align to four bytes. The one-texel textures
    // are white RGBA8, depth32, a cube plus one flat RGBA16F, and RGBA32Uint.
    crate::uniforms::FRAME_GLOBALS_SIZE
        + size_of_val(&DEFAULT_ATTRIBUTE_BYTES) as u64
        + INITIAL_INSTANCE_CAPACITY
        + size_of::<super::light_grid::TiledLights>() as u64
        + 4
        + 4
        + 7 * 8
        + 16
}

pub(super) fn create_buffer(
    device: &wgpu::Device,
    label: &str,
    size: u64,
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: super::budget::buffer_capacity(size).unwrap_or(size),
        usage: usage | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

impl Renderer {
    pub(super) fn ensure_core(&mut self, device: &wgpu::Device, uploads: &mut UploadQueue) {
        if self.core.is_some() {
            return;
        }
        let frame_layout = pipeline::frame_layout(device);
        let material_layout = pipeline::material_layout(device);
        let frame_buffer = create_buffer(
            device,
            "engine frame globals",
            crate::uniforms::FRAME_GLOBALS_SIZE,
            wgpu::BufferUsages::UNIFORM,
        );
        let frame_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("engine frame globals"),
            layout: &frame_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: frame_buffer.as_entire_binding(),
            }],
        });
        let white = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("engine white"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        uploads.stage_texture(
            &white,
            crate::upload::TextureRegion {
                mip_level: 0,
                x: 0,
                y: 0,
                width: 1,
                height: 1,
            },
            4,
            &[255; 4],
        );
        let defaults_buffer = create_buffer(
            device,
            "engine default attributes",
            std::mem::size_of_val(&DEFAULT_ATTRIBUTE_BYTES) as u64,
            wgpu::BufferUsages::VERTEX,
        );
        // Cannot fail: offset 0, 48 bytes.
        let _ = uploads.stage_buffer(
            &defaults_buffer,
            0,
            bytemuck::cast_slice(&DEFAULT_ATTRIBUTE_BYTES),
        );
        let default_sampler = self.sampler(device, SamplerDesc::LINEAR);
        // Storage-buffer layouts for 1..=4 buffers, needed while building
        // material bind groups.
        for count in 1..=crate::shader::MATERIAL_BUFFER_SLOTS as u8 {
            self.pipelines.buffer_layout(device, count);
        }
        let instance_capacity = INITIAL_INSTANCE_CAPACITY;
        let shadow_layout = super::shadows::receive_layout(device);
        let shadow_sampler = super::shadows::comparison_sampler(device);
        let shadow_placeholder = super::shadows::placeholder_view(device);
        let environment_placeholders = super::ibl::placeholders(device);
        let environment_sampler = super::ibl::environment_sampler(device);
        let light_grid_placeholder = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("engine light grid placeholder"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba32Uint,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
            .create_view(&wgpu::TextureViewDescriptor::default());
        // Buffers start zeroed.
        let tiled_lights_placeholder = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("engine tiled lights placeholder"),
            size: std::mem::size_of::<super::light_grid::TiledLights>() as u64,
            usage: wgpu::BufferUsages::UNIFORM,
            mapped_at_creation: false,
        });
        self.core = Some(Core {
            frame_layout,
            material_layout,
            unlit_material_layout: OnceLock::new(),
            shadow_layout,
            shadow_sampler,
            shadow_placeholder,
            environment_placeholders,
            environment_sampler,
            light_grid_placeholder,
            tiled_lights_placeholder,
            frame_buffer,
            frame_group,
            white_view: white.create_view(&wgpu::TextureViewDescriptor::default()),
            default_sampler,
            defaults_buffer,
            instances: create_buffer(
                device,
                "engine instances",
                instance_capacity,
                // Occlusion culling reads the records in a compute pass.
                wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::STORAGE,
            ),
            instance_capacity,
            instance_upload: None,
            unlit_table: Default::default(),
        });
    }

    fn sampler(&mut self, device: &wgpu::Device, desc: SamplerDesc) -> wgpu::Sampler {
        let desc = desc.normalized();
        self.samplers
            .entry(desc)
            .or_insert_with(|| device.create_sampler(&desc.to_wgpu()))
            .clone()
    }
}

/// The capacity of the instance buffer for `needed` bytes, growing from
/// `current`: at least doubled, but never past the device's buffer size
/// `limit`. More than `limit` bytes cannot be drawn at all.
pub(super) fn instance_capacity(
    needed: u64,
    current: u64,
    limit: u64,
) -> Result<u64, crate::error::RenderError> {
    if needed > limit {
        return Err(crate::error::RenderError::ResourceUnavailable(format!(
            "{needed} instance bytes exceed the device's buffer limit {limit}"
        )));
    }
    Ok(needed.max(current.saturating_mul(2)).min(limit))
}

impl Core {
    pub(super) fn inventory(&self, collector: &mut super::budget::Collector) {
        use super::budget::TextureOwner;
        for buffer in [
            &self.frame_buffer,
            &self.defaults_buffer,
            &self.instances,
            &self.tiled_lights_placeholder,
        ] {
            collector.buffer(buffer);
        }
        for view in [
            &self.white_view,
            &self.shadow_placeholder,
            &self.environment_placeholders.0,
            &self.environment_placeholders.1,
            &self.light_grid_placeholder,
        ] {
            collector.view(TextureOwner::Placeholder, view);
        }
        collector.pipelines(
            0,
            0,
            0,
            3 + usize::from(self.unlit_material_layout.get().is_some()),
        );
        self.unlit_table.inventory(collector);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::RenderError;

    #[test]
    fn doubling_stops_at_the_limit() {
        assert_eq!(instance_capacity(1000, 800, 4096), Ok(1600));
        assert_eq!(instance_capacity(3000, 2048, 4096), Ok(4096));
        assert_eq!(instance_capacity(4096, 4000, 4096), Ok(4096));
        // Doubling the largest capacity does not overflow.
        assert_eq!(
            instance_capacity(10, u64::MAX / 2 + 1, u64::MAX),
            Ok(u64::MAX)
        );
    }

    #[test]
    fn more_than_the_limit_is_an_error() {
        match instance_capacity(4097, 4096, 4096) {
            Err(RenderError::ResourceUnavailable(message)) => {
                assert!(
                    message.contains("4097") && message.contains("4096"),
                    "{message}"
                );
            }
            other => panic!("expected ResourceUnavailable, got {other:?}"),
        }
    }

    #[test]
    fn growth_never_shrinks() {
        for (needed, current) in [(1, 1), (5, 4), (100, 64), (65, 64)] {
            let capacity = instance_capacity(needed, current, 1 << 20).unwrap();
            assert!(
                capacity >= needed && capacity >= current,
                "{needed} {current}"
            );
        }
    }
}
