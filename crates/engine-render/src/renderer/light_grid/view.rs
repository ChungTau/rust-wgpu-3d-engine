//! Conservative perspective light bounds and bounded mask construction.

use crate::renderer::precache::metrics::PipelineDevice;

use bytemuck::{Pod, Zeroable};
use engine_core::Projection;
use engine_core::glam::Mat4;

use super::{ForwardLightingFallback as Fallback, ForwardLightingMode as Mode, GridLayout};
use crate::RenderError;
use crate::uniforms::{LocalLightRecord, MAX_TILED_LIGHTS};
use crate::upload::{TextureRegion, UploadQueue};

const TILE: u32 = 64;
const SLICES: u32 = 16;
const MAX_CELLS: u32 = 65_536;
const TEXEL_BYTES: u32 = 16;
const WORKGROUP: u32 = 8;

#[cfg(test)]
mod tests;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct View {
    view: Mat4,
    projection: Mat4,
    size: [u32; 2],
    near: f64,
    log: [f32; 2],
}

impl View {
    pub(super) fn new(
        view: Mat4,
        projection: Mat4,
        size: [u32; 2],
        camera: Projection,
    ) -> Result<Self, Fallback> {
        let Projection::Perspective { fov_y, near, far } = camera else {
            return Err(Fallback::UnsupportedProjection);
        };
        if !(view.is_finite()
            && projection.is_finite()
            && 0.0 < fov_y
            && fov_y < std::f32::consts::PI
            && projection.x_axis.x > 0.0
            && projection.y_axis.y > 0.0
            && near.is_finite()
            && far.is_finite()
            && 0.0 < near
            && near < far)
        {
            return Err(Fallback::UnsupportedProjection);
        }
        let near = f64::from(near);
        let scale = f64::from(SLICES) / (f64::from(far) / near).log2();
        let log = [scale as f32, (-near.log2() * scale) as f32];
        // Keep fragment log2(w) and its affine mapping well conditioned.
        if near < 1e-12 || far > 1e12 || !(0.0..=256.0).contains(&log[0]) || !log[1].is_finite() {
            return Err(Fallback::UnsupportedProjection);
        }
        Ok(Self {
            view,
            projection,
            size,
            near,
            log,
        })
    }

    fn span(self, light: &LocalLightRecord, shape: Shape) -> Span {
        let [x, y, z, range] = light.position_range.map(f64::from);
        let max = [shape.tiles[0] - 1, shape.tiles[1] - 1, SLICES - 1, 0];
        if range <= 0.0 || ![x, y, z, range].into_iter().all(f64::is_finite) {
            return Span {
                first: [0; 4],
                last: max,
            };
        }

        let reach = range * 1.001 * 1.0001;
        let columns = self.view.to_cols_array_2d().map(|v| v.map(f64::from));
        let bound = |row: usize| {
            let basis = [columns[0][row], columns[1][row], columns[2][row]];
            let terms = [basis[0] * x, basis[1] * y, basis[2] * z, columns[3][row]];
            let centre: f64 = terms.iter().sum();
            let radius = reach * basis.iter().map(|v| v * v).sum::<f64>().sqrt();
            // Bound cancellation in float clip coordinates and perspective interpolation.
            let error = 64.0
                * f64::from(f32::EPSILON)
                * (terms.iter().map(|v| v.abs()).sum::<f64>() + radius);
            (centre - radius - error, centre + radius + error)
        };
        let (z0, z1) = bound(2);
        let (near, far) = (-z1, -z0);
        // Empty spans retain the original indices in both builders.
        if far < self.near {
            return Span {
                first: [1, 0, 0, 0],
                last: [0; 4],
            };
        }
        let slice = |depth: f64| {
            depth.max(self.near).log2() * f64::from(self.log[0]) + f64::from(self.log[1])
        };
        let (z0, z1) = guarded_span(slice(near), slice(far), max[2]);
        let mut span = Span {
            first: [0, 0, z0, 0],
            last: [max[0], max[1], z1, 0],
        };
        // Projecting a box that crosses/approaches the near plane cannot
        // provide a bounded screen rectangle. Its depth range is still valid.
        if near <= self.near {
            return span;
        }
        for (axis, scale) in [
            f64::from(self.projection.x_axis.x),
            -f64::from(self.projection.y_axis.y),
        ]
        .into_iter()
        .enumerate()
        {
            let (lo, hi) = bound(axis);
            let [lo, hi] = [lo * scale, hi * scale];
            let corners = [lo / near, lo / far, hi / near, hi / far];
            let ndc_lo = corners.into_iter().fold(f64::INFINITY, f64::min);
            let ndc_hi = corners.into_iter().fold(f64::NEG_INFINITY, f64::max);
            let pixel_tile =
                |ndc: f64| (ndc * 0.5 + 0.5) * (f64::from(self.size[axis]) / f64::from(TILE));
            (span.first[axis], span.last[axis]) =
                guarded_span(pixel_tile(ndc_lo), pixel_tile(ndc_hi), max[axis]);
        }
        span
    }
}

fn guarded_span(lo: f64, hi: f64, max: u32) -> (u32, u32) {
    if !lo.is_finite() || !hi.is_finite() {
        return (0, max);
    }
    // A full tile/slice protects both sides of rounding boundaries.
    let index = |v: f64| v.floor().clamp(0.0, f64::from(max)) as u32;
    (index(lo - 1.0), index(hi + 1.0))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Shape {
    tiles: [u32; 2],
    texels: u32,
}

impl Shape {
    fn new(size: [u32; 2], lights: usize, limit: u32) -> Result<Self, Fallback> {
        let tiles = size.map(|edge| edge.div_ceil(TILE));
        let shape = Self {
            tiles,
            texels: (lights as u32).div_ceil(128),
        };
        let [width, height] = shape.extent();
        if width == 0
            || height == 0
            || width > limit
            || height > limit
            || u64::from(width) * u64::from(height) > u64::from(MAX_CELLS * shape.texels)
        {
            return Err(Fallback::GridLimit);
        }
        Ok(shape)
    }

    fn extent(self) -> [u32; 2] {
        [self.tiles[0] * self.texels, self.tiles[1] * SLICES]
    }

    fn cells(self) -> u32 {
        self.tiles[0] * self.tiles[1] * SLICES
    }

    fn bytes(self) -> u64 {
        u64::from(self.cells() * self.texels * TEXEL_BYTES)
    }

    fn layout(self, view: View) -> GridLayout {
        GridLayout {
            rows: [
                [
                    -1.0,
                    self.tiles[0] as f32,
                    self.tiles[1] as f32,
                    TILE as f32,
                ],
                [view.log[0], view.log[1], SLICES as f32, 0.0],
                [0.0; 4],
            ],
            texels: self.texels,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Span {
    first: [u32; 4],
    last: [u32; 4],
}

impl Span {
    fn cells(self) -> u32 {
        let [x, y, z, _] =
            std::array::from_fn(|i| (self.last[i] + 1).saturating_sub(self.first[i]));
        x * y * z
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Bounds {
    shape: [u32; 4],
    lights: [Span; MAX_TILED_LIGHTS],
}

impl Bounds {
    fn new(view: View, shape: Shape, records: &[LocalLightRecord]) -> Self {
        let mut bounds = Self::zeroed();
        bounds.shape = [
            shape.tiles[0],
            shape.tiles[1],
            shape.texels,
            records.len() as u32,
        ];
        for (span, record) in bounds.lights.iter_mut().zip(records) {
            *span = view.span(record, shape);
        }
        bounds
    }

    fn compose(&self, shape: Shape, masks: &mut Vec<[u32; 4]>) {
        let width = shape.extent()[0] as usize;
        masks.clear();
        masks.resize(shape.cells() as usize * shape.texels as usize, [0; 4]);
        for (i, span) in self.lights[..self.shape[3] as usize].iter().enumerate() {
            if span.cells() == 0 {
                continue;
            }
            let bit = 1 << (i % 32);
            let lane = (i / 32) % 4;
            for z in span.first[2]..=span.last[2] {
                for y in span.first[1]..=span.last[1] {
                    let row = (z * shape.tiles[1] + y) as usize * width;
                    for x in span.first[0]..=span.last[0] {
                        masks[row + (x * shape.texels) as usize + i / 128][lane] |= bit;
                    }
                }
            }
        }
    }
}

struct Compute {
    pipeline: wgpu::ComputePipeline,
    input: wgpu::Buffer,
}

fn compute_supported(limits: &wgpu::Limits, format: wgpu::TextureFormatFeatures) -> bool {
    limits.max_compute_workgroup_size_x >= WORKGROUP
        && limits.max_compute_workgroup_size_y >= WORKGROUP
        && limits.max_compute_workgroup_size_z > 0
        && limits.max_compute_invocations_per_workgroup >= WORKGROUP * WORKGROUP
        && limits.max_storage_textures_per_shader_stage > 0
        && limits.max_uniform_buffers_per_shader_stage > 0
        && limits.max_uniform_buffer_binding_size >= size_of::<Bounds>() as u64
        && limits.max_buffer_size >= size_of::<Bounds>() as u64
        && format
            .allowed_usages
            .contains(wgpu::TextureUsages::STORAGE_BINDING)
        && format
            .flags
            .contains(wgpu::TextureFormatFeatureFlags::STORAGE_WRITE_ONLY)
}

impl Compute {
    fn create(device: &wgpu::Device) -> Result<Self, Fallback> {
        let format = wgpu::TextureFormat::Rgba32Uint.guaranteed_format_features(device.features());
        if !compute_supported(&device.limits(), format) {
            return Err(Fallback::ComputeUnsupported);
        }
        let (compute, error) = crate::scope::capture(device, || {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("engine view light bounds"),
                source: wgpu::ShaderSource::Wgsl(include_str!("view.wgsl").into()),
            });
            let pipeline = device.create_engine_compute(&wgpu::ComputePipelineDescriptor {
                label: Some("engine view light masks"),
                layout: None,
                module: &module,
                entry_point: Some("main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
            let input = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("engine view light bounds"),
                size: size_of::<Bounds>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            Self { pipeline, input }
        });
        if error.is_some() {
            return Err(Fallback::ComputeCreation);
        }
        Ok(compute)
    }
}

struct Texture {
    shape: Shape,
    mode: Mode,
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    binding: Option<wgpu::BindGroup>,
    id: u64,
}

struct Key {
    view: View,
    positions: Vec<[f32; 4]>,
    memberships: u32,
}

#[derive(Default)]
pub(super) struct ViewGrid {
    key: Option<Key>,
    texture: Option<Texture>,
    compute: Option<Result<Compute, Fallback>>,
    gpu_resident: bool,
    gpu_pending: bool,
}

pub(super) struct Prepared {
    pub(super) layout: GridLayout,
    pub(super) texture: u64,
    pub(super) cells: u32,
    pub(super) memberships: u32,
    pub(super) bytes: u64,
    pub(super) upload_bytes: u64,
    pub(super) bounds_rebuilt: bool,
    pub(super) dispatch: bool,
}

impl ViewGrid {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare(
        &mut self,
        device: &wgpu::Device,
        uploads: &mut UploadQueue,
        view: View,
        records: &[LocalLightRecord],
        mode: Mode,
        next_id: &mut u64,
        masks: &mut Vec<[u32; 4]>,
    ) -> Result<Result<Prepared, Fallback>, RenderError> {
        let limits = device.limits();
        let shape = match Shape::new(view.size, records.len(), limits.max_texture_dimension_2d) {
            Ok(shape) => shape,
            Err(reason) => return Ok(Err(reason)),
        };
        let [width, height] = shape.extent();
        let compute = if mode == Mode::ViewGpu {
            if [width, height]
                .into_iter()
                .any(|edge| edge.div_ceil(WORKGROUP) > limits.max_compute_workgroups_per_dimension)
            {
                return Ok(Err(Fallback::ComputeUnsupported));
            }
            match self.compute.get_or_insert_with(|| Compute::create(device)) {
                Ok(compute) => Some(&*compute),
                Err(reason) => return Ok(Err(*reason)),
            }
        } else {
            None
        };
        if self
            .texture
            .as_ref()
            .is_none_or(|t| t.shape != shape || t.mode != mode)
        {
            let (mut texture, error) = crate::scope::capture(device, || {
                let usage = wgpu::TextureUsages::TEXTURE_BINDING
                    | if compute.is_some() {
                        wgpu::TextureUsages::STORAGE_BINDING
                    } else {
                        wgpu::TextureUsages::COPY_DST
                    };
                #[cfg(test)]
                let usage = usage | wgpu::TextureUsages::COPY_SRC;
                let texture = device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("engine view light masks"),
                    size: wgpu::Extent3d {
                        width,
                        height,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba32Uint,
                    usage,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                });
                let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
                let binding = compute.map(|compute| {
                    device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("engine view light bounds and masks"),
                        layout: &compute.pipeline.get_bind_group_layout(0),
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: compute.input.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: wgpu::BindingResource::TextureView(&view),
                            },
                        ],
                    })
                });
                Texture {
                    shape,
                    mode,
                    texture,
                    view,
                    binding,
                    id: 0,
                }
            });
            if error.is_some() {
                return Ok(Err(if compute.is_some() {
                    Fallback::ComputeCreation
                } else {
                    Fallback::MaskCreation
                }));
            }
            *next_id += 1;
            texture.id = *next_id;
            self.texture = Some(texture);
            self.key = None;
        }
        let Some(texture) = &self.texture else {
            return Ok(Err(Fallback::MaskCreation));
        };
        let rebuild = !self.key.as_ref().is_some_and(|key| {
            key.view == view
                && key
                    .positions
                    .iter()
                    .eq(records.iter().map(|record| &record.position_range))
        });
        let mut upload_bytes = 0;
        if rebuild {
            let bounds = Bounds::new(view, shape, records);
            self.gpu_resident = false;
            if let Some(compute) = compute {
                uploads.stage_buffer(&compute.input, 0, bytemuck::bytes_of(&bounds))?;
                upload_bytes = size_of::<Bounds>() as u64;
            } else {
                bounds.compose(shape, masks);
                uploads.stage_texture(
                    &texture.texture,
                    TextureRegion {
                        mip_level: 0,
                        x: 0,
                        y: 0,
                        width,
                        height,
                    },
                    width * TEXEL_BYTES,
                    bytemuck::cast_slice(masks),
                );
                upload_bytes = shape.bytes();
            }
            let key = self.key.get_or_insert_with(|| Key {
                view,
                positions: Vec::new(),
                memberships: 0,
            });
            key.view = view;
            key.positions.clear();
            key.positions
                .extend(records.iter().map(|record| record.position_range));
            key.memberships = bounds.lights[..records.len()]
                .iter()
                .map(|span| span.cells())
                .sum();
        }
        Ok(Ok(Prepared {
            layout: shape.layout(view),
            texture: texture.id,
            cells: shape.cells(),
            memberships: self.key.as_ref().map_or(0, |key| key.memberships),
            bytes: shape.bytes(),
            upload_bytes,
            bounds_rebuilt: rebuild,
            dispatch: compute.is_some() && !self.gpu_resident,
        }))
    }

    pub(super) fn encode(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        timestamps: Option<wgpu::ComputePassTimestampWrites<'_>>,
    ) {
        let (Some(Ok(compute)), Some(texture)) = (&self.compute, &self.texture) else {
            return;
        };
        let Some(binding) = &texture.binding else {
            return;
        };
        let [width, height] = texture.shape.extent();
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("engine view light masks"),
            timestamp_writes: timestamps,
        });
        pass.set_pipeline(&compute.pipeline);
        pass.set_bind_group(0, binding, &[]);
        pass.dispatch_workgroups(width.div_ceil(WORKGROUP), height.div_ceil(WORKGROUP), 1);
        self.gpu_pending = true;
    }

    pub(super) fn start_frame(&mut self) {
        self.gpu_pending = false;
    }

    pub(super) fn submitted(&mut self) {
        self.gpu_resident |= self.gpu_pending;
        self.gpu_pending = false;
    }

    pub(super) fn texture(&self, id: u64) -> Option<&wgpu::TextureView> {
        self.texture
            .as_ref()
            .filter(|texture| texture.id == id)
            .map(|texture| &texture.view)
    }

    pub(super) fn capacity(&self) -> usize {
        self.key.as_ref().map_or(0, |key| key.positions.capacity())
    }
}

impl ViewGrid {
    pub(super) fn inventory(&self, collector: &mut crate::renderer::budget::Collector) {
        if let Some(texture) = &self.texture {
            collector.texture(
                crate::renderer::budget::TextureOwner::Lighting,
                &texture.texture,
            );
        }
        if let Some(key) = &self.key {
            collector.vec(&key.positions);
        }
        match &self.compute {
            Some(Ok(compute)) => {
                collector.buffer(&compute.input);
                collector.pipelines(1, 0, 0, 0);
            }
            Some(Err(_)) => collector.pipelines(0, 1, 0, 0),
            None => {}
        }
    }
}
