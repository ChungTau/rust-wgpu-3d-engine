//! Device resources and the bounded uniform matching the private PBR fragment.

use bytemuck::{Pod, Zeroable};
use engine_core::glam::Vec3;
use engine_core::half::f32_to_f16_bits;

use crate::baked::{BakedAsset, BakedFallback, TimeBlend};
use crate::renderer::budget::{Collector, TextureOwner};
use crate::scope;
use crate::upload::{Rgba16Layer, UploadQueue};

const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const USAGE: wgpu::TextureUsages =
    wgpu::TextureUsages::TEXTURE_BINDING.union(wgpu::TextureUsages::COPY_DST);
pub(super) const MAX_CELLS: usize = 64;
const MAX_PROBES: usize = 32;
const MAX_GPU_BYTES: u64 = 128 << 20;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Probe {
    minimum: [f32; 4],
    maximum: [f32; 4],
    center: [f32; 4],
    rank: [i32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Uniform {
    grid_origin: [f32; 4],
    grid_spacing: [f32; 4],
    grid_dimensions: [u32; 4],
    cells_and_layers: [u32; 4],
    time: [f32; 4],
    cells: [[[f32; 4]; 9]; MAX_CELLS],
    probes: [Probe; MAX_PROBES],
}

const UNIFORM_BYTES: u64 = size_of::<Uniform>() as u64;
const _: () = assert!(UNIFORM_BYTES == 11_344);

struct Layout {
    atlas: [u32; 2],
    full_atlas: bool,
    side: u32,
    layers: u32,
    texture_bytes: u64,
    staging_bytes: u64,
    ordered: Vec<usize>,
}

impl Layout {
    fn new(
        asset: &BakedAsset,
        device: &wgpu::Device,
        full_atlas: bool,
    ) -> Result<Self, BakedFallback> {
        let data = asset.data();
        let mut ordered: Vec<_> = (0..data.probes.len()).collect();
        ordered.sort_unstable_by_key(|&i| {
            let bounds = data.probes[i].bounds;
            (std::cmp::Reverse(bounds.priority), bounds.id)
        });
        let side = data.probes.iter().map(|p| p.size).max().unwrap_or(1);
        let layers = (18 * data.probes.len() as u32).max(6);
        let atlas = if full_atlas { data.atlas_size } else { [1, 1] };
        let atlas_bytes = u64::from(atlas[0]) * u64::from(atlas[1]) * 3 * 8;
        let staged_cubes = data
            .probes
            .iter()
            .flat_map(|p| p.texels.iter())
            .map(|pixels| pixels.len() as u64 * 8)
            .sum::<u64>();
        let cube_texels: u64 = (0..=side.ilog2())
            .map(|level| u64::from(side >> level).pow(2))
            .sum();
        let texture_bytes = atlas_bytes + cube_texels * u64::from(layers) * 8;
        if texture_bytes + UNIFORM_BYTES > MAX_GPU_BYTES {
            return Err(BakedFallback::AssetLimit);
        }
        let limits = device.limits();
        let format = FORMAT.guaranteed_format_features(device.features());
        if !supports_bindings(&limits, format, atlas, side, layers) {
            return Err(BakedFallback::DeviceLimits);
        }
        Ok(Self {
            atlas,
            full_atlas,
            side,
            layers,
            texture_bytes,
            staging_bytes: atlas_bytes + staged_cubes,
            ordered,
        })
    }

    fn uniform(&self, asset: &BakedAsset, time: TimeBlend) -> Uniform {
        let mut out = Uniform::zeroed();
        let data = asset.data();
        let (layers, factor) = time.layers();
        out.cells_and_layers[2] = layers[0] as u32;
        out.cells_and_layers[3] = layers[1] as u32;
        out.time[0] = factor;
        out.grid_spacing = [1.0; 4];
        if let Some(grid) = data
            .sh_grid
            .as_ref()
            .filter(|grid| grid.cells.len() <= MAX_CELLS)
        {
            out.grid_origin = grid.origin.extend(0.0).to_array();
            out.grid_spacing = grid.spacing.extend(0.0).to_array();
            out.grid_dimensions[..3].copy_from_slice(&grid.dimensions);
            for (index, cell) in grid.blended_cells(time).enumerate() {
                if let Some(cell) = cell {
                    out.cells_and_layers[index / 32] |= 1 << (index % 32);
                    out.cells[index] = cell.coefficients.map(|c| c.extend(0.0).to_array());
                }
            }
        }
        out.grid_dimensions[3] = self.ordered.len() as u32;
        for (slot, &index) in self.ordered.iter().enumerate() {
            let probe = &data.probes[index];
            let prefix = self.side.ilog2() - probe.max_mip();
            out.probes[slot] = Probe {
                minimum: probe
                    .bounds
                    .min
                    .extend(probe.bounds.fade_distance)
                    .to_array(),
                maximum: probe.bounds.max.extend(prefix as f32).to_array(),
                center: probe
                    .bounds
                    .center
                    .extend(probe.max_mip() as f32)
                    .to_array(),
                rank: [probe.bounds.priority, 0, 0, 0],
            };
        }
        out
    }
}

fn supports_bindings(
    limits: &wgpu::Limits,
    format: wgpu::TextureFormatFeatures,
    atlas: [u32; 2],
    side: u32,
    layers: u32,
) -> bool {
    limits.max_bind_groups >= 4
        && limits.max_bindings_per_bind_group >= 9
        && limits.max_uniform_buffers_per_shader_stage >= 4
        && limits.max_uniform_buffer_binding_size >= UNIFORM_BYTES
        && limits.max_sampled_textures_per_shader_stage >= 12
        && limits.max_samplers_per_shader_stage >= 7
        && limits.max_vertex_attributes >= 11
        && limits.max_vertex_buffers >= 3
        && limits.max_inter_stage_shader_variables >= 6
        && limits.max_texture_array_layers >= layers.max(3)
        && atlas
            .into_iter()
            .chain([side])
            .all(|side| side <= limits.max_texture_dimension_2d)
        && format.allowed_usages.contains(USAGE)
        && format
            .flags
            .contains(wgpu::TextureFormatFeatureFlags::FILTERABLE)
}

pub(in crate::renderer) struct Gpu {
    layout: Layout,
    atlas: wgpu::Texture,
    cubes: wgpu::Texture,
    uniform: wgpu::Buffer,
    atlas_view: wgpu::TextureView,
    cube_view: wgpu::TextureView,
    sampler: wgpu::Sampler,
    pub(super) group: wgpu::BindGroup,
    pub(in crate::renderer) epoch: u64,
    time: TimeBlend,
}

impl Gpu {
    pub(super) fn new(
        asset: &BakedAsset,
        time: TimeBlend,
        device: &wgpu::Device,
        uploads: &mut UploadQueue,
        binding: &wgpu::BindGroupLayout,
        epoch: u64,
        full_atlas: bool,
    ) -> Result<Self, BakedFallback> {
        let layout = Layout::new(asset, device, full_atlas)?;
        if !uploads.can_admit_ordinary(layout.staging_bytes + UNIFORM_BYTES) {
            return Err(BakedFallback::UploadBudget);
        }
        let ((atlas, cubes, uniform, atlas_view, cube_view, sampler, group), fail) =
            scope::capture(device, || {
                let atlas = texture(
                    device,
                    "baked irradiance atlas",
                    layout.atlas,
                    3,
                    1,
                    wgpu::TextureViewDimension::D2Array,
                );
                let cubes = texture(
                    device,
                    "baked reflection cubes",
                    [layout.side; 2],
                    layout.layers,
                    layout.side.ilog2() + 1,
                    wgpu::TextureViewDimension::CubeArray,
                );
                let uniform = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("baked lighting uniform"),
                    size: UNIFORM_BYTES,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let atlas_view = atlas.create_view(&wgpu::TextureViewDescriptor {
                    dimension: Some(wgpu::TextureViewDimension::D2Array),
                    ..Default::default()
                });
                let cube_view = cubes.create_view(&wgpu::TextureViewDescriptor {
                    dimension: Some(wgpu::TextureViewDimension::CubeArray),
                    ..Default::default()
                });
                let sampler = super::super::ibl::environment_sampler(device);
                let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("baked lighting bind group"),
                    layout: binding,
                    entries: &bindings(&uniform, &atlas_view, &cube_view, &sampler),
                });
                (atlas, cubes, uniform, atlas_view, cube_view, sampler, group)
            });
        if let Some(fail) = fail {
            log::debug!("baked lighting resource creation rejected: {fail}");
            return Err(BakedFallback::DeviceSetup);
        }
        let gpu = Self {
            layout,
            atlas,
            cubes,
            uniform,
            atlas_view,
            cube_view,
            sampler,
            group,
            epoch,
            time,
        };
        let layers = gpu.layers(asset);
        uploads
            .stage_rgba16_layers(layers)
            .map_err(|_| BakedFallback::DeviceSetup)?;
        gpu.stage_time(asset, time, uploads)?;
        Ok(gpu)
    }

    pub(in crate::renderer) fn bindings(&self) -> [wgpu::BindGroupEntry<'_>; 4] {
        bindings(
            &self.uniform,
            &self.atlas_view,
            &self.cube_view,
            &self.sampler,
        )
    }

    pub(super) fn update(
        &mut self,
        asset: &BakedAsset,
        time: TimeBlend,
        uploads: &mut UploadQueue,
    ) -> Result<(), BakedFallback> {
        if self.time != time {
            self.stage_time(asset, time, uploads)?;
            self.time = time;
        }
        Ok(())
    }

    fn stage_time(
        &self,
        asset: &BakedAsset,
        time: TimeBlend,
        uploads: &mut UploadQueue,
    ) -> Result<(), BakedFallback> {
        if !uploads.can_admit_ordinary(UNIFORM_BYTES) {
            return Err(BakedFallback::UploadBudget);
        }
        let uniforms = self.layout.uniform(asset, time);
        uploads
            .stage_buffer(&self.uniform, 0, bytemuck::bytes_of(&uniforms))
            .map_err(|_| BakedFallback::UploadBudget)
    }

    fn layers<'a>(&'a self, asset: &BakedAsset) -> Vec<Rgba16Layer<'a>> {
        let data = asset.data();
        let mut layers: Vec<_> = data
            .atlas
            .iter()
            .enumerate()
            .map(|(layer, pixels)| Rgba16Layer {
                texture: &self.atlas,
                mip: 0,
                layer: layer as u32,
                bytes: if self.layout.full_atlas {
                    half_rgba(pixels)
                } else {
                    half_rgba(&[Vec3::ZERO])
                },
            })
            .collect();
        for (slot, &index) in self.layout.ordered.iter().enumerate() {
            let probe = &data.probes[index];
            let prefix = self.layout.side.ilog2() - probe.max_mip();
            for (time, chain) in probe.texels.iter().enumerate() {
                let mut offset = 0;
                for level in 0..=probe.max_mip() {
                    let pixels = ((probe.size >> level) as usize).pow(2);
                    for face in 0..6 {
                        let layer = 6 * (slot * 3 + time) + face;
                        layers.push(Rgba16Layer {
                            texture: &self.cubes,
                            mip: prefix + level,
                            layer: layer as u32,
                            bytes: half_rgba(&chain[offset..offset + pixels]),
                        });
                        offset += pixels;
                    }
                }
            }
        }
        layers
    }

    pub(super) fn inventory(&self, collector: &mut Collector) {
        collector.texture(TextureOwner::BakedLighting, &self.atlas);
        collector.texture(TextureOwner::BakedLighting, &self.cubes);
        collector.buffer(&self.uniform);
        collector.vec(&self.layout.ordered);
    }

    pub(super) fn gpu_bytes(&self) -> u64 {
        self.layout.texture_bytes + self.uniform.size()
    }
}

fn bindings<'a>(
    uniform: &'a wgpu::Buffer,
    atlas: &'a wgpu::TextureView,
    cubes: &'a wgpu::TextureView,
    sampler: &'a wgpu::Sampler,
) -> [wgpu::BindGroupEntry<'a>; 4] {
    [
        wgpu::BindGroupEntry {
            binding: 0,
            resource: uniform.as_entire_binding(),
        },
        wgpu::BindGroupEntry {
            binding: 1,
            resource: wgpu::BindingResource::TextureView(atlas),
        },
        wgpu::BindGroupEntry {
            binding: 2,
            resource: wgpu::BindingResource::TextureView(cubes),
        },
        wgpu::BindGroupEntry {
            binding: 3,
            resource: wgpu::BindingResource::Sampler(sampler),
        },
    ]
}

fn texture(
    device: &wgpu::Device,
    label: &str,
    size: [u32; 2],
    layers: u32,
    mip_level_count: u32,
    view: wgpu::TextureViewDimension,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: size[0],
            height: size[1],
            depth_or_array_layers: layers,
        },
        mip_level_count,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: FORMAT,
        usage: USAGE,
        view_formats: &[],
        texture_binding_view_dimension: Some(view),
    })
}

fn half_rgba(pixels: &[Vec3]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(pixels.len() * 8);
    for color in pixels {
        for value in color.extend(1.0).to_array() {
            bytes.extend_from_slice(&f32_to_f16_bits(value).to_le_bytes());
        }
    }
    bytes
}

pub(super) fn group_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    layout_with(device, None)
}

pub(in crate::renderer) fn layout_with(
    device: &wgpu::Device,
    extra: Option<wgpu::BindGroupLayoutEntry>,
) -> wgpu::BindGroupLayout {
    let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty,
        count: None,
    };
    let texture = |binding, view_dimension| {
        entry(
            binding,
            wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension,
                multisampled: false,
            },
        )
    };
    let entries = [
        entry(
            0,
            wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: std::num::NonZeroU64::new(UNIFORM_BYTES),
            },
        ),
        texture(1, wgpu::TextureViewDimension::D2Array),
        texture(2, wgpu::TextureViewDimension::CubeArray),
        entry(
            3,
            wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        ),
    ];
    let entries: Vec<_> = entries.into_iter().chain(extra).collect();
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("baked lighting layout"),
        entries: &entries,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn baked_binding_admission_rejects_insufficient_limits_and_format() {
        let limits = wgpu::Limits::default();
        let filterable = FORMAT.guaranteed_format_features(wgpu::Features::empty());
        assert!(supports_bindings(&limits, filterable, [32, 16], 128, 18));
        assert!(!supports_bindings(
            &limits,
            filterable,
            [32, 16],
            128,
            limits.max_texture_array_layers + 1
        ));
        assert!(!supports_bindings(
            &limits,
            filterable,
            [limits.max_texture_dimension_2d + 1, 16],
            1,
            6
        ));
        let small_uniform = wgpu::Limits {
            max_uniform_buffer_binding_size: UNIFORM_BYTES - 1,
            ..limits.clone()
        };
        assert!(!supports_bindings(&small_uniform, filterable, [1, 1], 1, 6));
        let unfilterable = wgpu::TextureFormatFeatures {
            flags: wgpu::TextureFormatFeatureFlags::empty(),
            ..filterable
        };
        assert!(!supports_bindings(&limits, unfilterable, [1, 1], 1, 6));
    }
}
