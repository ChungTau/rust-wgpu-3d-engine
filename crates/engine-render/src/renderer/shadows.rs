//! The directional light's cascaded shadow map: splitting the view into
//! cascades, fitting a layer of the map to each, choosing the casters and
//! drawing them depth-only.
//!
//! The map (a 2D array, one layer per cascade) is bound with a comparison
//! sampler at `@group(3)` of every material pipeline; the prelude's
//! `directional_shadow` reads it. Without shadows a 1×1 placeholder is bound
//! and `FrameGlobals::shadow_params.x` is 0, so the lookup returns "lit"
//! without sampling.

mod mask;

pub(super) use mask::has_cutoff;

use crate::renderer::precache::metrics::PipelineDevice;

use std::collections::HashMap;

use engine_core::glam::camera::rh::proj::directx as rh_zo;
use engine_core::glam::{Mat4, Vec3, Vec4};
use engine_core::{Aabb, Camera, Frustum, Projection};

use super::mirrors::{MaterialBindings, MaterialGpu, MaterialMirror, Mirrors, lookup};
use super::pipeline_cache::Pipelines;
use super::shadow_reuse::{Assignment, FrameStamp, MapReuse};
use super::shared::{Core, create_buffer};
use super::streaming::geometry::DrawMesh;
use super::streaming::{DrawPass, DrawReads, PassPins, Streaming, stream_error};
use crate::draw_list::{self, SortScratch, sort_stable_by_key};
use crate::error::RenderError;
use crate::handle::{NodeHandle, ShaderHandle};
use crate::material::{CullMode, FrontFace, RenderState};
use crate::pipeline::{self, MaterialLayout, MeshLayoutKey};
use crate::scene::{MeshUsage, Scene, ShadowSettings};
use crate::streaming::geometry::ResidentCut;
use crate::uniforms::{INSTANCE_ATTRIBUTES, MAX_SHADOW_CASCADES, ShadowGlobals};
use crate::upload::UploadQueue;
use mask::Mask;

/// Format of the shadow map.
pub(super) const SHADOW_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

/// Accepted shadow map sizes.
const SHADOW_SIZE_RANGE: std::ops::RangeInclusive<u32> = 16..=8192;
const SHADOW_LAYER_UNIFORM_BYTES: u64 = 64;

pub(super) fn map_size(requested: u32, limits: &wgpu::Limits) -> u32 {
    requested
        .clamp(*SHADOW_SIZE_RANGE.start(), *SHADOW_SIZE_RANGE.end())
        .min(limits.max_texture_dimension_2d)
}

/// Casters may sit this many radii of the whole shadow distance's sphere
/// beyond a cascade's sphere, towards the light.
const CASTER_REACH: f32 = 2.0;

const SHADOW_WGSL: &str = "
@group(0) @binding(0) var<uniform> light_view_proj: mat4x4<f32>;

struct InstanceInput {
    @location(11) model_0: vec4<f32>,
    @location(12) model_1: vec4<f32>,
    @location(13) model_2: vec4<f32>,
    @location(14) model_3: vec4<f32>,
};

@vertex
fn vs_main(@location(0) position: vec3<f32>, instance: InstanceInput) -> @builtin(position) vec4<f32> {
    let model = mat4x4<f32>(instance.model_0, instance.model_1, instance.model_2, instance.model_3);
    return light_view_proj * (model * vec4<f32>(position, 1.0));
}
";

/// Where one cascade of the shadow map looks.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct CascadeFit {
    /// Clip-from-world matrix of the cascade's layer.
    pub view_proj: Mat4,
    /// Width of one texel in world units.
    pub texel: f32,
    /// Depth range of the layer in world units.
    pub depth_range: f32,
    /// View depth at which the cascade ends.
    pub end: f32,
}

/// The frame's cascades.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Cascades {
    /// Number of cascades in use (1..=4).
    pub count: usize,
    pub fits: [CascadeFit; MAX_SHADOW_CASCADES],
}

impl Cascades {
    /// The shadow part of `FrameGlobals`.
    pub(crate) fn globals(&self, settings: &ShadowSettings, size: u32) -> ShadowGlobals {
        let mut globals = ShadowGlobals {
            view_proj: [Mat4::IDENTITY; MAX_SHADOW_CASCADES],
            splits: [0.0; 4],
            params: [
                self.count as f32,
                1.0 / size as f32,
                settings.cascade_blend,
                0.0,
            ],
            normal_bias: [0.0; 4],
            depth_bias: [0.0; 4],
        };
        for (i, fit) in self.fits[..self.count].iter().enumerate() {
            globals.view_proj[i] = fit.view_proj;
            globals.splits[i] = fit.end;
            globals.normal_bias[i] = settings.normal_bias * fit.texel;
            globals.depth_bias[i] = settings.depth_bias * fit.texel / fit.depth_range;
        }
        globals
    }
}

/// View depths at which each of `count` cascades between `near` and `far`
/// ends: `lambda` mixes geometric lengths (1) with even ones (0). The last is
/// `far`.
pub(crate) fn split_depths(near: f32, far: f32, count: usize, lambda: f32) -> [f32; 4] {
    let mut splits = [0.0; 4];
    let count = count.clamp(1, MAX_SHADOW_CASCADES);
    for (i, split) in splits[..count].iter_mut().enumerate() {
        let t = (i + 1) as f32 / count as f32;
        let even = near + (far - near) * t;
        // Geometric lengths need a positive near plane (orthographic cameras
        // may start at 0 or behind the camera).
        let geometric = if near > 0.0 {
            near * (far / near).powf(t)
        } else {
            even
        };
        *split = lambda * geometric + (1.0 - lambda) * even;
    }
    splits[count - 1] = far;
    splits
}

/// Fits the cascades of a light travelling along `direction` to the part of
/// `camera`'s view nearer than `settings.distance`. Each cascade is an
/// orthographic box around the bounding sphere of its slice of the view,
/// started early enough to hold the blend band of the previous cascade,
/// its centre snapped to whole texels (so shadows do not shimmer as the
/// camera moves), and reaching [`CASTER_REACH`] radii of the whole
/// distance's sphere further towards the light. `None` for a degenerate
/// camera or direction.
pub(crate) fn fit(
    camera: &Camera,
    aspect: f32,
    direction: Vec3,
    settings: &ShadowSettings,
    size: u32,
) -> Option<Cascades> {
    let direction = direction.try_normalize()?;
    // Half the view's height at view depth z is `base + slope * z`.
    let (near, far, base, slope) = match camera.projection {
        Projection::Perspective { fov_y, near, far } => (near, far, 0.0, (fov_y * 0.5).tan()),
        Projection::Orthographic { height, near, far } => (near, far, height * 0.5, 0.0),
    };
    let far = far.min(settings.distance).max(near);
    let world_from_view = camera.view_matrix().inverse();
    let sphere = |z0: f32, z1: f32| {
        let mut corners = [Vec3::ZERO; 8];
        for (k, z) in [z0, z1].into_iter().enumerate() {
            let h = base + slope * z;
            let w = h * aspect;
            for (j, (x, y)) in [(-w, -h), (w, -h), (w, h), (-w, h)].into_iter().enumerate() {
                corners[k * 4 + j] = world_from_view.transform_point3(Vec3::new(x, y, -z));
            }
        }
        let centre = corners.iter().copied().sum::<Vec3>() / 8.0;
        let radius = corners
            .iter()
            .map(|c| c.distance(centre))
            .fold(0.0_f32, f32::max);
        // Two texels of margin on each side, for snapping the centre to the
        // texel grid and for the 3x3 filter; then rounded up so small
        // changes of the view do not resize the box.
        let radius = radius * size as f32 / (size as f32 - 4.0);
        ((radius * 16.0).ceil() / 16.0, centre)
    };
    let (whole, _) = sphere(near, far);
    let reach = whole * CASTER_REACH;
    let light_view = light_view(direction);
    let count = (settings.cascades as usize).clamp(1, MAX_SHADOW_CASCADES);
    let ends = split_depths(near, far, count, settings.split_lambda);
    let mut fits = [CascadeFit::default(); MAX_SHADOW_CASCADES];
    // Where each slice starts for the blend band: the shader measures the
    // first cascade's band over `[0, end]`, not from the near plane, so the
    // second cascade is fitted to that band.
    let mut start = 0.0;
    let mut previous_start = 0.0;
    for i in 0..count {
        let end = ends[i];
        // The previous cascade blends into this one over its last
        // `cascade_blend` of length: cover that band too.
        let from = (start - settings.cascade_blend * (start - previous_start)).max(near);
        let (radius, centre) = sphere(from, end);
        if !(radius.is_finite() && radius > 0.0 && centre.is_finite()) {
            return None;
        }
        let c = light_view.transform_point3(centre);
        let texel = 2.0 * radius / size as f32;
        let (cx, cy) = ((c.x / texel).floor() * texel, (c.y / texel).floor() * texel);
        // The light looks down -Z: towards the light is +Z in light space.
        let towards_light = c.z + radius + reach;
        let away = c.z - radius;
        let projection = rh_zo::orthographic(
            cx - radius,
            cx + radius,
            cy - radius,
            cy + radius,
            -towards_light,
            -away,
        );
        fits[i] = CascadeFit {
            view_proj: projection * light_view,
            texel,
            depth_range: towards_light - away,
            end,
        };
        previous_start = start;
        start = end;
    }
    Some(Cascades { count, fits })
}

/// A rotation looking along `direction` (unit length).
fn light_view(direction: Vec3) -> Mat4 {
    let up = if direction.y.abs() > 0.99 {
        Vec3::Z
    } else {
        Vec3::Y
    };
    let f = direction;
    let s = f.cross(up).normalize();
    let u = s.cross(f);
    Mat4::from_cols(
        Vec4::new(s.x, u.x, -f.x, 0.0),
        Vec4::new(s.y, u.y, -f.y, 0.0),
        Vec4::new(s.z, u.z, -f.z, 0.0),
        Vec4::W,
    )
}

/// One shadow caster: a node whose instances are drawn into the layers of
/// `mask` of a shadow map (cascades of the directional light's, or faces of
/// the local lights'). Its instance records are written once, whatever the
/// number of layers; each layer's [`ShadowRun`]s point into them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ShadowDraw {
    /// Bit `i` set: the node is drawn into layer `i`.
    pub mask: u32,
    pub pipeline: u32,
    pub mesh: u32,
    /// Scene material slot, used only for alpha-tested casters.
    pub material: Option<u32>,
    pub node: u32,
    pub instances: u32,
}

/// One shadow draw call: `instance_count` records from `first_instance`
/// (counted from the start of the map's casters' records) drawn into
/// `layer` with one pipeline and mesh.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ShadowRun {
    pub layer: u32,
    pub pipeline: u32,
    pub mesh: u32,
    pub material: Option<u32>,
    pub first_instance: u32,
    pub instance_count: u32,
}

/// The position of `mask` in the binary reflected Gray code sequence (the
/// inverse of `n ^ (n >> 1)`). Neighbouring masks in that order differ in
/// one layer, so fewer of a layer's runs are cut by casters that do not
/// draw into it than in numeric order. Nested masks keep their nesting:
/// each layer's masks stay together.
fn gray_rank(mask: u32) -> u32 {
    let mut rank = mask;
    let mut shift = 1;
    while shift < u32::BITS {
        rank ^= rank >> shift;
        shift <<= 1;
    }
    rank
}

/// Layers a caster's mask can name.
const MAX_MASK_LAYERS: usize = u32::BITS as usize;

/// Orders casters once across all layers and fills the runs in layer,
/// pipeline, mesh, mask material and first instance order.
///
/// Casters arrive in node order and sort stably by pipeline, mesh, mask
/// material and the Gray code rank of the layer mask. A layer can extend a
/// run when the next caster matches those bindings and its records follow
/// on. With nested layer masks, every caster with the same bindings in that
/// layer is consecutive.
///
/// The reference layout expands each caster into one record per layer.
/// The same instances and material bindings draw into each layer either way.
pub(super) fn plan_runs(
    casters: &mut Vec<ShadowDraw>,
    runs: &mut Vec<ShadowRun>,
    scratch: &mut SortScratch<ShadowDraw>,
    reference: bool,
    masked: bool,
) {
    runs.clear();
    if reference {
        let count = casters.len();
        for i in 0..count {
            let caster = casters[i];
            let mut rest = caster.mask & caster.mask.wrapping_sub(1);
            casters[i].mask = caster.mask & !rest;
            while rest != 0 {
                let bit = rest.isolate_lowest_one();
                rest &= !bit;
                casters.push(ShadowDraw {
                    mask: bit,
                    ..caster
                });
            }
        }
        casters.sort_unstable_by_key(|c| {
            (
                c.mask.trailing_zeros(),
                c.pipeline,
                c.mesh,
                c.material,
                c.node,
            )
        });
    } else if masked {
        sort_stable_by_key(
            casters,
            |c| {
                (u128::from(c.pipeline) << 96)
                    | (u128::from(c.mesh) << 64)
                    | (u128::from(c.material.unwrap_or_default()) << 32)
                    | u128::from(gray_rank(c.mask))
            },
            scratch,
        );
    } else {
        sort_stable_by_key(
            casters,
            |c| {
                (u128::from(c.pipeline) << 64)
                    | (u128::from(c.mesh) << 32)
                    | u128::from(gray_rank(c.mask))
            },
            scratch,
        );
    }
    // The run of each layer the next caster may extend.
    let mut open = [usize::MAX; MAX_MASK_LAYERS];
    let mut first = 0u32;
    for caster in casters.iter() {
        let mut bits = caster.mask;
        while bits != 0 {
            let layer = bits.trailing_zeros();
            bits &= bits - 1;
            let slot = &mut open[layer as usize];
            match runs.get_mut(*slot) {
                Some(run)
                    if run.pipeline == caster.pipeline
                        && run.mesh == caster.mesh
                        && run.material == caster.material
                        && run.first_instance + run.instance_count == first =>
                {
                    run.instance_count += caster.instances;
                }
                _ => {
                    *slot = runs.len();
                    runs.push(ShadowRun {
                        layer,
                        pipeline: caster.pipeline,
                        mesh: caster.mesh,
                        material: caster.material,
                        first_instance: first,
                        instance_count: caster.instances,
                    });
                }
            }
        }
        first += caster.instances;
    }
    if masked {
        runs.sort_unstable_by_key(|r| (r.layer, r.pipeline, r.mesh, r.material, r.first_instance));
    } else {
        runs.sort_unstable_by_key(|r| (r.layer, r.pipeline, r.mesh, r.first_instance));
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct PipelineKey {
    mesh_layout: u32,
    cull: CullMode,
    front_face: FrontFace,
    mask: Option<Mask>,
}

struct ShadowPipeline {
    pipeline: wgpu::RenderPipeline,
    defaults: bool,
}

/// The shadow map and what draws into it. Created when shadows are first
/// used; dropped with the device.
pub(super) struct ShadowMap {
    size: u32,
    /// One render-target view, uniform buffer and bind group per layer.
    layers: Vec<ShadowLayer>,
    pass_layout: wgpu::BindGroupLayout,
    pipeline_layout: wgpu::PipelineLayout,
    mask_layouts: HashMap<MaterialLayout, wgpu::PipelineLayout>,
    mask_module: Option<wgpu::ShaderModule>,
    module: wgpu::ShaderModule,
    keys: HashMap<PipelineKey, u32>,
    pipelines: Vec<ShadowPipeline>,
    /// The whole map (all layers), for `@group(3)` of material pipelines.
    pub(super) view: wgpu::TextureView,
    /// Unique per map, for the `@group(3)` bind group cache.
    pub(super) id: u64,
    /// The frame's draw calls ([`plan_runs`]), sorted by layer.
    runs: Vec<ShadowRun>,
    /// The casters' sort scratch.
    sort: SortScratch<ShadowDraw>,
    reuse: Option<Box<MapReuse>>,
    /// A returned command buffer may still write the array on another timeline.
    raw_writes: bool,
}

struct ShadowLayer {
    view: wgpu::TextureView,
    uniform: wgpu::Buffer,
    group: wgpu::BindGroup,
}

impl ShadowMap {
    pub(super) fn allocation_bytes(size: u32, layers: usize) -> u64 {
        let size = u64::from(size);
        (size * size * 4 + SHADOW_LAYER_UNIFORM_BYTES) * layers as u64
    }

    pub(super) fn new(device: &wgpu::Device, size: u32, layers: u32, id: u64) -> Self {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("engine shadow map"),
            size: wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: layers,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: SHADOW_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: Some(wgpu::TextureViewDimension::D2Array),
        });
        let pass_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("engine shadow pass"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(SHADOW_LAYER_UNIFORM_BYTES),
                },
                count: None,
            }],
        });
        let layers = (0..layers)
            .map(|layer| {
                let view = texture.create_view(&wgpu::TextureViewDescriptor {
                    label: Some("engine shadow cascade"),
                    dimension: Some(wgpu::TextureViewDimension::D2),
                    base_array_layer: layer,
                    array_layer_count: Some(1),
                    ..Default::default()
                });
                let uniform = create_buffer(
                    device,
                    "engine shadow pass",
                    SHADOW_LAYER_UNIFORM_BYTES,
                    wgpu::BufferUsages::UNIFORM,
                );
                let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("engine shadow pass"),
                    layout: &pass_layout,
                    entries: &[wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform.as_entire_binding(),
                    }],
                });
                ShadowLayer {
                    view,
                    uniform,
                    group,
                }
            })
            .collect();
        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("engine shadow map"),
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("engine shadow pass"),
            bind_group_layouts: &[Some(&pass_layout)],
            immediate_size: 0,
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("engine shadow pass"),
            source: wgpu::ShaderSource::Wgsl(SHADOW_WGSL.into()),
        });
        Self {
            size,
            layers,
            pass_layout,
            pipeline_layout,
            mask_layouts: HashMap::new(),
            mask_module: None,
            module,
            keys: HashMap::new(),
            pipelines: Vec::new(),
            view,
            id,
            runs: Vec::new(),
            sort: SortScratch::new(),
            reuse: None,
            raw_writes: false,
        }
    }

    pub(super) fn begin_reuse(
        &mut self,
        frame: Option<FrameStamp>,
        matrices: impl IntoIterator<Item = Mat4>,
        assignments: impl IntoIterator<Item = Option<Assignment>>,
    ) {
        if let Some(frame) = frame.filter(|_| !self.raw_writes) {
            self.reuse
                .get_or_insert_with(Box::default)
                .begin(frame, matrices, assignments);
        } else {
            self.invalidate_reuse();
        }
    }

    pub(super) fn invalidate_reuse(&mut self) {
        self.reuse = None;
    }

    pub(super) fn expose_for_raw_commands(&mut self) {
        self.raw_writes = true;
        self.invalidate_reuse();
    }

    pub(super) fn confirm_reuse(&mut self) {
        if let Some(reuse) = &mut self.reuse {
            reuse.confirm();
        }
    }

    pub(super) fn reused_layers(&self) -> u32 {
        self.reuse.as_deref().map_or(0, MapReuse::reused)
    }

    pub(super) fn reuse_report(&self, recorded: u32) -> super::ShadowReuseLayers {
        self.reuse.as_deref().map_or(
            super::ShadowReuseLayers {
                recorded,
                external_writes: self.raw_writes,
                ..super::ShadowReuseLayers::default()
            },
            |reuse| reuse.report(recorded),
        )
    }

    /// The capacities of its per-frame buffers (draw calls, sort
    /// scratch), to tell whether any grew.
    pub(super) fn scratch_capacities(&self) -> (usize, [usize; 5], usize) {
        (
            self.runs.capacity(),
            self.sort.capacities(),
            self.reuse.as_deref().map_or(0, MapReuse::capacity),
        )
    }

    /// Whether the map has this size and number of layers.
    pub(super) fn is(&self, size: u32, layers: usize) -> bool {
        self.size == size && self.layers.len() == layers
    }

    /// The depth-only pipeline for a mesh layout and material state.
    #[allow(clippy::too_many_arguments)]
    fn pipeline(
        &mut self,
        device: &wgpu::Device,
        mesh_layout: u32,
        mesh: &MeshLayoutKey,
        state: &RenderState,
        mask: Option<Mask>,
        core: &Core,
        pipelines: &Pipelines,
        mirrors: &Mirrors,
    ) -> Result<Option<u32>, RenderError> {
        let key = PipelineKey {
            mesh_layout,
            cull: state.cull,
            front_face: state.front_face,
            mask,
        };
        if let Some(&id) = self.keys.get(&key) {
            return Ok(Some(id));
        }
        let position_only;
        let plan;
        let (attrs, defaults, instance_attrs, module, layout, fragment) = if let Some(mask) = mask {
            let invalid_mask =
                |message: &str| RenderError::Validation(format!("shadow mask: {message}"));
            let info = mirrors
                .shaders
                .get(ShaderHandle::UNLIT.index() as usize)
                .and_then(Option::as_ref)
                .ok_or_else(|| invalid_mask("missing built-in vertex inputs"))?;
            plan = pipeline::plan_vertex_inputs(&mesh.layout, &info.info)
                .map_err(|message| invalid_mask(&message))?;
            let group = match mask.layout {
                MaterialLayout::Public => &core.material_layout,
                MaterialLayout::UnlitFiltered => core.unlit_material_layout(device),
                shape => pipelines
                    .cooked
                    .as_ref()
                    .and_then(|cache| cache.layout(shape))
                    .ok_or_else(|| invalid_mask("missing cooked material layout"))?,
            };
            let layout = self.mask_layouts.entry(mask.layout).or_insert_with(|| {
                device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("engine shadow mask"),
                    bind_group_layouts: &[Some(&self.pass_layout), Some(group)],
                    immediate_size: 0,
                })
            });
            let module = self.mask_module.get_or_insert_with(|| {
                device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("engine shadow mask"),
                    source: wgpu::ShaderSource::Wgsl(mask::SOURCE.into()),
                })
            });
            (
                plan.mesh.as_slice(),
                plan.defaults.as_slice(),
                &INSTANCE_ATTRIBUTES[..],
                &*module,
                &*layout,
                Some(mask.entry()),
            )
        } else {
            let Some(position) = mesh
                .layout
                .find(engine_core::mesh::VertexSemantic::Position)
            else {
                return Ok(None);
            };
            position_only = [wgpu::VertexAttribute {
                format: crate::convert::vertex_format(position.format),
                offset: u64::from(position.offset),
                shader_location: 0,
            }];
            (
                &position_only[..],
                &[][..],
                &INSTANCE_ATTRIBUTES[..4],
                &self.module,
                &self.pipeline_layout,
                None,
            )
        };
        let mut buffers = [
            Some(wgpu::VertexBufferLayout {
                array_stride: u64::from(mesh.layout.stride),
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: attrs,
            }),
            Some(wgpu::VertexBufferLayout {
                array_stride: crate::uniforms::INSTANCE_STRIDE,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: instance_attrs,
            }),
            None,
        ];
        let buffer_count = if defaults.is_empty() {
            2
        } else {
            buffers[2] = Some(wgpu::VertexBufferLayout {
                array_stride: 0,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: defaults,
            });
            3
        };
        let pipeline = device.create_shadow_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(if mask.is_some() {
                "engine masked shadow caster"
            } else {
                "engine shadow caster"
            }),
            layout: Some(layout),
            vertex: wgpu::VertexState {
                module,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &buffers[..buffer_count],
            },
            primitive: pipeline::primitive_state(mesh, state),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: SHADOW_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                // A little slope-scaled bias for surfaces at grazing angles;
                // the rest is done by the receiver.
                bias: wgpu::DepthBiasState {
                    constant: 0,
                    slope_scale: 1.0,
                    clamp: 0.0,
                },
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: fragment.map(|entry_point| wgpu::FragmentState {
                module,
                entry_point: Some(entry_point),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[],
            }),
            multiview_mask: None,
            cache: None,
        });
        let id = self.pipelines.len() as u32;
        self.pipelines.push(ShadowPipeline {
            pipeline,
            defaults: !defaults.is_empty(),
        });
        self.keys.insert(key, id);
        Ok(Some(id))
    }

    pub(super) fn plan_reads(
        &self,
        cut: Option<&ResidentCut>,
        mirrors: &Mirrors,
        local: bool,
        reads: &mut DrawReads,
        mut note_mask: impl FnMut(u32, &MaterialGpu, DrawPass, &mut DrawReads),
    ) {
        for run in &self.runs {
            if let Some(material) = run.material
                && let Some(gpu) = material_gpu(mirrors, material)
            {
                note_mask(
                    material,
                    gpu,
                    DrawPass::Shadow {
                        layer: run.layer,
                        local,
                    },
                    reads,
                );
            }
            if cut.is_some()
                && let Some(paged) = mirrors.paged_meshes.get(&run.mesh)
                && !reads.has_geometry_shadow(paged.handle, run.layer, local)
                && let Some(read) =
                    DrawMesh::resolve(mirrors, cut, run.mesh).and_then(|mesh| mesh.geometry_read())
            {
                reads.note_geometry_shadow(run.layer, local, read);
            }
        }
    }

    /// Records one shadow pass per layer in use (one per matrix of
    /// `view_proj`): clears the layer and draws its runs of the frame
    /// ([`collect_casters`]), whose instances are counted from the start of
    /// `instance_bytes` in `instances`. Returns the number of passes and
    /// their recorded commands.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uploads: &mut UploadQueue,
        view_proj: &[Mat4],
        mirrors: &Mirrors,
        core: &Core,
        instance_bytes: std::ops::Range<u64>,
        cut: Option<&ResidentCut>,
        streaming: &mut Option<Box<Streaming>>,
    ) -> Result<(u32, super::FrameWork, [u64; 2]), RenderError> {
        let runs = &self.runs;
        let mut passes = 0;
        let mut work = super::FrameWork::default();
        let mut geometry_work = [0_u64; 2];
        let mut i = 0;
        let reused = self.reused_layers();
        for (index, (layer, matrix)) in self.layers.iter().zip(view_proj).enumerate() {
            if reused & (1 << index) != 0 {
                continue;
            }
            uploads.stage_buffer(
                &layer.uniform,
                0,
                bytemuck::bytes_of(&matrix.to_cols_array()),
            )?;
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("engine shadow pass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &layer.view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            passes += 1;
            let index = index as u32;
            if runs.get(i).is_none_or(|r| r.layer != index) {
                continue;
            }
            pass.set_bind_group(0, Some(&layer.group), &[]);
            work.bind_group_calls += 1;
            pass.set_vertex_buffer(1, core.instances.slice(instance_bytes.clone()));
            let mut defaults_bound = false;
            // The pipeline and mesh bound last in this pass.
            let mut bound = None;
            let mut pins = streaming
                .as_deref_mut()
                .map_or_else(PassPins::default, Streaming::take_pass_pins);
            while let Some(run) = runs.get(i).filter(|r| r.layer == index) {
                i += 1;
                let (Some(pipeline), Some(mesh)) = (
                    self.pipelines.get(run.pipeline as usize),
                    DrawMesh::resolve(mirrors, cut, run.mesh),
                ) else {
                    continue;
                };
                if pipeline.defaults && !defaults_bound {
                    pass.set_vertex_buffer(2, core.defaults_buffer.slice(..));
                    defaults_bound = true;
                }
                let key = (run.pipeline, run.mesh, run.material);
                if bound != Some(key)
                    && let Some(material) = run.material
                {
                    let (gpu, group) = material_gpu(mirrors, material)
                        .and_then(|gpu| mask::group(gpu).map(|group| (gpu, group)))
                        .ok_or_else(|| {
                            RenderError::Validation("shadow mask lost its material binding".into())
                        })?;
                    pass.set_bind_group(1, Some(group), &[]);
                    work.bind_group_calls += 1;
                    if let Some(pin) = Mask::new(gpu).texture_pin(gpu) {
                        streaming
                            .as_deref_mut()
                            .ok_or_else(|| {
                                stream_error(
                                    crate::streaming::session::SessionError::HostNotAttached,
                                )
                            })?
                            .queue_texture_pin(&mut pins, pin)?;
                    }
                }
                let range = run.first_instance..run.first_instance + run.instance_count;
                match mesh {
                    DrawMesh::Ordinary(mesh) => {
                        if bound != Some(key) {
                            pass.set_pipeline(&pipeline.pipeline);
                            work.pipeline_binds += 1;
                            pass.set_vertex_buffer(0, mesh.vertex.slice(..));
                            if let Some((buffer, format)) = &mesh.index {
                                pass.set_index_buffer(buffer.slice(..), *format);
                            }
                            bound = Some(key);
                        }
                        if mesh.index.is_some() {
                            pass.draw_indexed(0..mesh.element_count, 0, range);
                        } else {
                            pass.draw(0..mesh.element_count, range);
                        }
                        work.draws = work.draws.saturating_add(1);
                    }
                    DrawMesh::Paged(paged) => {
                        pass.set_pipeline(&pipeline.pipeline);
                        work.pipeline_binds += 1;
                        bound = None;
                        let (draws, _) = paged.encode(&mut pass, range, &mut pins, false)?;
                        work.draws = work.draws.saturating_add(draws);
                    }
                }
            }
            for (total, count) in geometry_work.iter_mut().zip(pins.geometry_work) {
                *total = total.saturating_add(count);
            }
            if let Some(streaming) = streaming {
                streaming.record_pass_pins(pins, false, None)?;
            } else if !pins.geometry.is_empty() || !pins.textures.is_empty() {
                return Err(stream_error(
                    crate::streaming::session::SessionError::HostNotAttached,
                ));
            }
        }
        Ok((passes, work, geometry_work))
    }
}

/// The `@group(3)` layout of material pipelines: the shadow map and its
/// comparison sampler.
pub(super) fn receive_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("engine shadow receive"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Depth,
                    view_dimension: wgpu::TextureViewDimension::D2Array,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::Cube,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 4,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 5,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Depth,
                    view_dimension: wgpu::TextureViewDimension::D2Array,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 6,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 7,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Uint,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 8,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<
                        super::light_grid::TiledLights,
                    >() as u64),
                },
                count: None,
            },
        ],
    })
}

/// The comparison sampler of the shadow map (bilinear, so 3×3 lookups give
/// smooth penumbrae).
pub(super) fn comparison_sampler(device: &wgpu::Device) -> wgpu::Sampler {
    device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("engine shadow comparison"),
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        address_mode_w: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        compare: Some(wgpu::CompareFunction::LessEqual),
        ..Default::default()
    })
}

/// What `@group(3)` binds: the shadow map and the environment's specular
/// cube and BRDF table.
pub(super) struct Group3Views<'a> {
    pub shadow: &'a wgpu::TextureView,
    pub shadow_sampler: &'a wgpu::Sampler,
    pub local_shadow: &'a wgpu::TextureView,
    pub specular: &'a wgpu::TextureView,
    pub brdf: &'a wgpu::TextureView,
    pub sampler: &'a wgpu::Sampler,
    /// The screen-space ambient occlusion map (a placeholder without it).
    pub ambient_occlusion: &'a wgpu::TextureView,
    /// The light grid and the tiled lights (placeholders without them).
    pub light_grid: &'a wgpu::TextureView,
    pub tiled_lights: &'a wgpu::Buffer,
}

/// A `@group(3)` bind group.
pub(super) fn group3(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    views: &Group3Views<'_>,
) -> wgpu::BindGroup {
    let view = |binding, view| wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::TextureView(view),
    };
    let sampler = |binding, sampler| wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::Sampler(sampler),
    };
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("engine shadows and environment"),
        layout,
        entries: &[
            view(0, views.shadow),
            sampler(1, views.shadow_sampler),
            view(2, views.specular),
            view(3, views.brdf),
            sampler(4, views.sampler),
            view(5, views.local_shadow),
            view(6, views.ambient_occlusion),
            view(7, views.light_grid),
            wgpu::BindGroupEntry {
                binding: 8,
                resource: views.tiled_lights.as_entire_binding(),
            },
        ],
    })
}

/// A 1×1 depth texture bound when the frame has no shadows.
pub(super) fn placeholder_view(device: &wgpu::Device) -> wgpu::TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("engine shadow placeholder"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: SHADOW_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: Some(wgpu::TextureViewDimension::D2Array),
        })
        .create_view(&wgpu::TextureViewDescriptor {
            label: Some("engine shadow placeholder"),
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        })
}

fn material_gpu(mirrors: &Mirrors, material: u32) -> Option<&MaterialGpu> {
    mirrors
        .materials
        .get(material as usize)?
        .as_ref()?
        .gpu
        .as_ref()
}

pub(super) fn mask_texture_pin(gpu: &MaterialGpu) -> Option<&super::streaming::TexturePin> {
    Mask::new(gpu).texture_pin(gpu)
}

/// Whether a node with these bounds can cast into the shadow map.
pub(super) fn may_cast(light_frustum: &Frustum, bounds: Option<&Aabb>) -> bool {
    bounds.is_none_or(|b| light_frustum.intersects_aabb(b))
}

/// The node's world bounds, when they are known (static, non-instanced).
pub(super) fn node_bounds(
    scene: &Scene,
    node: &crate::Node,
    mesh: crate::handle::MeshHandle,
) -> Option<Aabb> {
    let entry = scene.meshes.get(mesh.index(), mesh.generation())?;
    (node.instances.is_none() && entry.info.usage == MeshUsage::Static)
        .then(|| entry.info.bounds.transformed(&node.transform))
}

fn trackable_material(
    scene: &Scene,
    mirrors: &Mirrors,
    handle: crate::handle::MaterialHandle,
    material: &MaterialMirror,
    gpu: &MaterialGpu,
    masked: bool,
) -> bool {
    if matches!(
        gpu.bindings(),
        MaterialBindings::Raw(..) | MaterialBindings::Streamed(_)
    ) {
        return false;
    }
    let Some(entry) = scene.materials.get(handle.index(), handle.generation()) else {
        return false;
    };
    if entry.revision != material.revision || entry.binding_revision != material.binding_revision {
        return false;
    }
    if !masked {
        return true;
    }
    let Some(handle) = entry.material.textures[0] else {
        return material.deps[0] == 0;
    };
    let Some(entry) = scene.textures.get(handle.index(), handle.generation()) else {
        return false;
    };
    lookup(
        &mirrors.textures,
        handle.index(),
        handle.generation(),
        |texture| texture.generation,
    )
    .is_some_and(|texture| texture.revision == entry.revision && texture.epoch == material.deps[0])
}

/// Appends a caster to `draws` for every node that casts into any of
/// `frusta` (layer i for frustum i, at most 32), with the layers it casts
/// into as its mask, plans the map's runs ([`plan_runs`]) and returns the
/// number of casters: visible nodes with `cast_shadows`, a built-in,
/// unblended material and a triangle mesh, whose bounds (when known) reach
/// the layer. Nodes cast with the level of detail the main view draws them
/// with (`lods`).
#[allow(clippy::too_many_arguments)]
pub(super) fn collect_casters(
    device: &wgpu::Device,
    scene: &Scene,
    mirrors: &Mirrors,
    pipelines: &Pipelines,
    core: &Core,
    lods: &super::lod::LodLevels,
    cut: Option<&ResidentCut>,
    map: &mut ShadowMap,
    frusta: &[Frustum],
    draws: &mut Vec<ShadowDraw>,
) -> Result<u32, RenderError> {
    let frusta = &frusta[..frusta.len().min(MAX_MASK_LAYERS)];
    let mut has_mask = false;
    for (index, generation, node) in scene.nodes.iter() {
        let instances = node.instance_count() as u32;
        if !node.visible || !node.cast_shadows || instances == 0 {
            continue;
        }
        let Some(Some(material)) = mirrors
            .materials
            .get(node.material.index() as usize)
            .map(|m| {
                m.as_ref()
                    .filter(|m| m.generation == node.material.generation())
            })
        else {
            continue;
        };
        let Some(gpu) = material.gpu.as_ref() else {
            continue;
        };
        if !gpu.shader.is_builtin() || gpu.state.blend.is_blended() {
            continue;
        }
        // The level of detail the main view draws (none when it hides
        // the node).
        let Some((mesh_handle, _)) = super::lod::node_mesh(lods, index, node) else {
            continue;
        };
        let index_in_meshes = mesh_handle.index();
        let (mesh_layout, ordinary) = match DrawMesh::resolve(mirrors, cut, index_in_meshes) {
            Some(DrawMesh::Ordinary(mesh)) if mesh.generation == mesh_handle.generation() => {
                (mesh.mesh_layout, Some(mesh))
            }
            Some(DrawMesh::Paged(_)) => {
                let Some(paged) = mirrors.paged_meshes.get(&index_in_meshes) else {
                    continue;
                };
                if paged.handle != mesh_handle {
                    continue;
                }
                (paged.layout, None)
            }
            _ => continue,
        };
        let Some(layout) = pipelines.mesh_layout(mesh_layout) else {
            continue;
        };
        if !layout.topology.is_triangles() {
            continue;
        }
        let bounds = node_bounds(scene, node, mesh_handle);
        let mut mask = 0u32;
        for (layer, frustum) in frusta.iter().enumerate() {
            if may_cast(frustum, bounds.as_ref()) {
                mask |= 1 << layer;
            }
        }
        if mask != 0 {
            let masked = !gpu.prepass
                && scene
                    .materials
                    .get(node.material.index(), node.material.generation())
                    .is_some_and(|entry| has_cutoff(&entry.material));
            let mask_key = masked.then(|| Mask::new(gpu));
            let Some(pipeline) = map.pipeline(
                device,
                mesh_layout,
                layout,
                &gpu.state,
                mask_key,
                core,
                pipelines,
                mirrors,
            )?
            else {
                continue;
            };
            if let Some(reuse) = &mut map.reuse {
                let trackable_mesh = ordinary.filter(|mesh| {
                    scene
                        .meshes
                        .get(mesh_handle.index(), mesh_handle.generation())
                        .is_some_and(|entry| {
                            entry.info.usage == MeshUsage::Static
                                && entry.revision == mesh.revision
                                && entry.vertex_revision == mesh.vertex_revision
                        })
                });
                match trackable_mesh {
                    Some(mesh)
                        if trackable_material(
                            scene,
                            mirrors,
                            node.material,
                            material,
                            gpu,
                            masked,
                        ) =>
                    {
                        reuse.caster(
                            mask,
                            NodeHandle::from_raw_parts(index, generation),
                            node,
                            mesh_handle,
                            mesh,
                            masked.then_some(material),
                            pipeline,
                        );
                    }
                    _ => reuse.untracked(mask),
                }
            }
            has_mask |= masked;
            draws.push(ShadowDraw {
                mask,
                pipeline,
                mesh: mesh_handle.index(),
                material: masked.then(|| node.material.index()),
                node: index,
                instances,
            });
        }
    }
    if let Some(reuse) = &mut map.reuse
        && let reused = reuse.select(frusta.len())
        && reused != 0
    {
        draws.retain_mut(|caster| {
            caster.mask &= !reused;
            caster.mask != 0
        });
        has_mask = has_mask && draws.iter().any(|draw| draw.material.is_some());
    }
    let casters = draws.len() as u32;
    plan_runs(
        draws,
        &mut map.runs,
        &mut map.sort,
        draw_list::reference(),
        has_mask,
    );
    Ok(casters)
}

impl super::Renderer {
    /// Prepares the frame's shadow map: fits the cascades, (re)creates the
    /// map at the requested size and number of layers, collects the casters
    /// into `shadow_draws` (each node once, with the cascades it casts
    /// into) and plans the map's draw calls. `None` (and no shadows) when
    /// [`RenderSettings::shadow_map_size`](crate::RenderSettings) is 0 or
    /// the view cannot be fitted.
    pub(super) fn prepare_shadows(
        &mut self,
        device: &wgpu::Device,
        scene: &Scene,
        aspect: f32,
        cut: Option<&ResidentCut>,
        reuse: Option<FrameStamp>,
        stats: &mut super::RenderStats,
    ) -> Result<Option<(Cascades, u32)>, RenderError> {
        self.shadow_draws.clear();
        let requested = self.settings.shadow_map_size;
        if requested == 0 {
            self.shadow_map = None;
            return Ok(None);
        }
        let limits = device.limits();
        let size = map_size(requested, &limits);
        let settings = scene.shadows();
        let Some(mut cascades) = fit(
            scene.camera(),
            aspect,
            scene.directional().direction,
            settings,
            size,
        ) else {
            return Ok(None);
        };
        cascades.count = cascades
            .count
            .min(limits.max_texture_array_layers as usize)
            .max(1);
        let Some(core) = self.core.as_ref() else {
            return Ok(None);
        };
        if self
            .shadow_map
            .as_ref()
            .is_none_or(|m| !m.is(size, cascades.count))
        {
            self.next_group3_id += 1;
            self.shadow_map = Some(ShadowMap::new(
                device,
                size,
                cascades.count as u32,
                self.next_group3_id,
            ));
        }
        let Some(map) = self.shadow_map.as_mut() else {
            return Ok(None);
        };
        map.begin_reuse(
            reuse,
            cascades.fits[..cascades.count]
                .iter()
                .map(|fit| fit.view_proj),
            (0..cascades.count).map(|index| Some(Assignment::Cascade(index as u8))),
        );
        let frusta: Vec<Frustum> = cascades.fits[..cascades.count]
            .iter()
            .map(|fit| Frustum::from_view_projection(&fit.view_proj))
            .collect();
        let casters = collect_casters(
            device,
            scene,
            &self.mirrors,
            &self.pipelines,
            core,
            &self.lod_levels,
            cut,
            map,
            &frusta,
            &mut self.shadow_draws,
        )?;
        stats.shadow_casters = casters;
        Ok(Some((cascades, size)))
    }
}

impl ShadowMap {
    pub(super) fn inventory(&self, collector: &mut super::budget::Collector) {
        collector.view(super::budget::TextureOwner::Shadow, &self.view);
        for layer in &self.layers {
            collector.buffer(&layer.uniform);
        }
        collector.pipelines(
            self.pipelines.len(),
            self.keys.len().saturating_sub(self.pipelines.len()),
            0,
            2 + self.mask_layouts.len(),
        );
        collector.vec(&self.layers);
        collector.vec(&self.runs);
        self.sort.inventory(collector);
        if let Some(reuse) = &self.reuse {
            reuse.inventory(collector);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn camera() -> Camera {
        Camera::perspective(1.0, 0.1, 100.0).looking_at(
            Vec3::new(0.0, 2.0, 5.0),
            Vec3::ZERO,
            Vec3::Y,
        )
    }

    fn settings(distance: f32, cascades: u32) -> ShadowSettings {
        ShadowSettings {
            distance,
            cascades,
            ..ShadowSettings::default()
        }
    }

    /// Whether `p` projects inside cascade `i`'s layer.
    fn inside(cascades: &Cascades, i: usize, p: Vec3) -> bool {
        let c = cascades.fits[i].view_proj.project_point3(p);
        c.x.abs() <= 1.0 && c.y.abs() <= 1.0 && (0.0..=1.0).contains(&c.z)
    }

    /// The world point at view depth `z` and normalised screen position
    /// (sx, sy) in -1..=1.
    fn view_point(camera: &Camera, aspect: f32, sx: f32, sy: f32, z: f32) -> Vec3 {
        let Projection::Perspective { fov_y, .. } = camera.projection else {
            unreachable!()
        };
        let h = (fov_y * 0.5).tan() * z;
        camera
            .view_matrix()
            .inverse()
            .transform_point3(Vec3::new(sx * h * aspect, sy * h, -z))
    }

    /// What each layer draws: `(layer, pipeline, mesh, node, instance)`,
    /// sorted, from the records the stream writes for `casters` (in order,
    /// each caster's instances) and the runs pointing into them.
    fn drawn(casters: &[ShadowDraw], runs: &[ShadowRun]) -> Vec<(u32, u32, u32, u32, u32)> {
        let records: Vec<(u32, u32, u32, u32)> = casters
            .iter()
            .flat_map(|c| (0..c.instances).map(move |i| (c.pipeline, c.mesh, c.node, i)))
            .collect();
        let mut out = Vec::new();
        for run in runs {
            let range =
                run.first_instance as usize..(run.first_instance + run.instance_count) as usize;
            for &(pipeline, mesh, node, i) in &records[range] {
                assert_eq!((pipeline, mesh), (run.pipeline, run.mesh), "{run:?}");
                out.push((run.layer, pipeline, mesh, node, i));
            }
        }
        out.sort_unstable();
        out
    }

    /// Casters of `n` nodes over `layers` layers with few pipelines and
    /// meshes; masks are intervals of layers (like cascades) or any set.
    fn random_casters(seed: &mut u64, n: u32, layers: u32) -> Vec<ShadowDraw> {
        let mut next = || {
            *seed ^= *seed << 13;
            *seed ^= *seed >> 7;
            *seed ^= *seed << 17;
            *seed
        };
        (0..n)
            .map(|node| {
                let r = next();
                let mask = if r % 3 == 0 {
                    (next() as u32) & ((1u64 << layers) - 1) as u32
                } else {
                    let a = (next() % u64::from(layers)) as u32;
                    let b = a + (next() % u64::from(layers - a)) as u32;
                    ((1u64 << (b + 1)) - (1u64 << a)) as u32
                };
                ShadowDraw {
                    material: None,
                    mask: mask.max(1),
                    pipeline: (next() % 2) as u32,
                    mesh: (next() % 3) as u32,
                    node: node * 2 + 1,
                    instances: 1 + (next() % 3) as u32,
                }
            })
            .collect()
    }

    #[test]
    fn each_caster_is_written_once_and_each_layer_draws_the_same_instances() {
        let mut seed = 0x1234_5678_9ABC_DEF1;
        for round in 0..200 {
            let layers = [1, 3, 4, 6, 16, 32][round % 6];
            let casters = random_casters(&mut seed, (round as u32 * 7) % 120, layers);
            let (mut deduplicated, mut reference) = (casters.clone(), casters.clone());
            let (mut runs, mut reference_runs) = (Vec::new(), Vec::new());
            plan_runs(
                &mut deduplicated,
                &mut runs,
                &mut SortScratch::new(),
                false,
                false,
            );
            plan_runs(
                &mut reference,
                &mut reference_runs,
                &mut SortScratch::new(),
                true,
                false,
            );
            let instances = |c: &[ShadowDraw]| c.iter().map(|c| c.instances).sum::<u32>();
            // One record per caster instance; per caster, layer and
            // instance in the reference layout.
            assert_eq!(instances(&deduplicated), instances(&casters));
            let per_layer: u32 = casters
                .iter()
                .map(|c| c.instances * c.mask.count_ones())
                .sum();
            assert_eq!(instances(&reference), per_layer);
            // Every layer draws the same instances with the same pipeline
            // and mesh.
            let expected: Vec<_> = {
                let mut v: Vec<_> = casters
                    .iter()
                    .flat_map(|c| {
                        (0..32)
                            .filter(move |l| c.mask & (1 << l) != 0)
                            .flat_map(move |l| {
                                (0..c.instances).map(move |i| (l, c.pipeline, c.mesh, c.node, i))
                            })
                    })
                    .collect();
                v.sort_unstable();
                v
            };
            assert_eq!(drawn(&deduplicated, &runs), expected, "round {round}");
            assert_eq!(
                drawn(&reference, &reference_runs),
                expected,
                "round {round}"
            );
            // Runs are sorted by layer, pipeline and mesh; the reference
            // has one per (layer, pipeline, mesh), the deduplicated layout
            // at most one per mask of that group.
            for r in [&runs, &reference_runs] {
                assert!(r.windows(2).all(|w| (
                    w[0].layer,
                    w[0].pipeline,
                    w[0].mesh,
                    w[0].first_instance
                ) < (
                    w[1].layer,
                    w[1].pipeline,
                    w[1].mesh,
                    w[1].first_instance
                )));
            }
            let mut groups: Vec<_> = reference_runs
                .iter()
                .map(|r| (r.layer, r.pipeline, r.mesh))
                .collect();
            let count = groups.len();
            groups.dedup();
            assert_eq!(groups.len(), count, "one reference run per group");
            for (layer, pipeline, mesh) in groups {
                let mut masks: Vec<u32> = casters
                    .iter()
                    .filter(|c| c.pipeline == pipeline && c.mesh == mesh)
                    .filter(|c| c.mask & (1 << layer) != 0)
                    .map(|c| c.mask)
                    .collect();
                masks.sort_unstable();
                masks.dedup();
                let runs_of = runs
                    .iter()
                    .filter(|r| (r.layer, r.pipeline, r.mesh) == (layer, pipeline, mesh))
                    .count();
                assert!(
                    runs_of >= 1 && runs_of <= masks.len(),
                    "{runs_of} > {masks:?}"
                );
            }
        }
    }

    #[test]
    fn gray_rank_inverts_the_gray_code() {
        for n in (0..5000u32).chain([u32::MAX, u32::MAX - 7, 1 << 31]) {
            assert_eq!(gray_rank(n ^ (n >> 1)), n);
        }
        // Nested (suffix) masks of three cascades stay together per layer.
        let mut masks = [0b100, 0b110, 0b111];
        masks.sort_unstable_by_key(|m| gray_rank(*m));
        for layer in 0..3 {
            let with: Vec<usize> = (0..3).filter(|&i| masks[i] & (1 << layer) != 0).collect();
            assert!(with.windows(2).all(|w| w[1] == w[0] + 1), "{masks:?}");
        }
    }

    #[test]
    fn casters_in_every_layer_draw_one_run_per_layer() {
        let casters: Vec<ShadowDraw> = (0..10)
            .map(|node| ShadowDraw {
                material: None,
                mask: 0b111,
                pipeline: 0,
                mesh: node % 2,
                node,
                instances: 2,
            })
            .collect();
        let mut deduplicated = casters.clone();
        let mut runs = Vec::new();
        plan_runs(
            &mut deduplicated,
            &mut runs,
            &mut SortScratch::new(),
            false,
            false,
        );
        let shape: Vec<_> = runs
            .iter()
            .map(|r| (r.layer, r.mesh, r.first_instance, r.instance_count))
            .collect();
        assert_eq!(
            shape,
            [
                (0, 0, 0, 10),
                (0, 1, 10, 10),
                (1, 0, 0, 10),
                (1, 1, 10, 10),
                (2, 0, 0, 10),
                (2, 1, 10, 10)
            ]
        );
        // Planning again (the next frame) gives the same result.
        let mut again = casters;
        let mut runs_again = vec![runs[0]; 3];
        plan_runs(
            &mut again,
            &mut runs_again,
            &mut SortScratch::new(),
            false,
            false,
        );
        assert_eq!((again, runs_again), (deduplicated, runs));
    }

    #[test]
    fn splits_mix_even_and_geometric_lengths() {
        assert_eq!(split_depths(1.0, 9.0, 2, 0.0), [5.0, 9.0, 0.0, 0.0]);
        let geometric = split_depths(1.0, 16.0, 4, 1.0);
        for (a, b) in geometric.iter().zip([2.0, 4.0, 8.0, 16.0]) {
            assert!((a - b).abs() < 1e-4, "{geometric:?}");
        }
        let mixed = split_depths(0.1, 50.0, 3, 0.75);
        assert!(mixed[0] < mixed[1] && mixed[1] < mixed[2] && mixed[2] == 50.0);
        // Orthographic cameras may start at 0: even splits.
        assert_eq!(split_depths(0.0, 8.0, 2, 1.0), [4.0, 8.0, 0.0, 0.0]);
        assert_eq!(split_depths(0.5, 4.0, 1, 0.5)[0], 4.0);
    }

    #[test]
    fn each_cascade_covers_its_slice_and_the_blend_band() {
        let camera = camera();
        let aspect = 1.5;
        let settings = settings(30.0, 4);
        let direction = Vec3::new(-0.3, -1.0, -0.2);
        let cascades = fit(&camera, aspect, direction, &settings, 1024).unwrap();
        assert_eq!(cascades.count, 4);
        let mut start = 0.1;
        for i in 0..4 {
            let end = cascades.fits[i].end;
            assert!(end > start);
            // Points of the slice, out to the screen's corners.
            for z in [start, (start + end) * 0.5, end] {
                for (sx, sy) in [
                    (-1.0, -1.0),
                    (1.0, -1.0),
                    (1.0, 1.0),
                    (-1.0, 1.0),
                    (0.0, 0.0),
                ] {
                    let p = view_point(&camera, aspect, sx, sy, z);
                    assert!(inside(&cascades, i, p), "cascade {i}, depth {z}, {p}");
                }
            }
            if i > 0 {
                // The previous cascade's blend band.
                let band = cascades.fits[i - 1].end
                    - settings.cascade_blend
                        * (cascades.fits[i - 1].end
                            - if i > 1 { cascades.fits[i - 2].end } else { 0.1 });
                let p = view_point(&camera, aspect, 1.0, 1.0, band);
                assert!(inside(&cascades, i, p), "band of {i}");
            }
            // Casters above the slice, towards the light.
            let p = view_point(&camera, aspect, 0.0, 0.0, end) - direction.normalize() * 10.0;
            assert!(inside(&cascades, i, p), "caster over {i}");
            start = end;
        }
        assert_eq!(cascades.fits[3].end, 30.0);
        // Near cascades have finer texels.
        assert!(cascades.fits[0].texel * 4.0 < cascades.fits[3].texel);
        let g = cascades.globals(&settings, 1024);
        assert_eq!(g.params, [4.0, 1.0 / 1024.0, 0.1, 0.0]);
        assert_eq!(g.splits[3], 30.0);
        assert!(g.normal_bias[0] > 0.0 && g.normal_bias[0] < g.normal_bias[3]);
        assert!(g.depth_bias.iter().all(|b| *b > 0.0));
    }

    #[test]
    fn unused_cascades_stay_identity() {
        let cascades = fit(&camera(), 1.0, Vec3::NEG_Y, &settings(10.0, 2), 256).unwrap();
        let g = cascades.globals(&settings(10.0, 2), 256);
        assert_eq!(g.params[0], 2.0);
        assert_eq!(g.view_proj[2], Mat4::IDENTITY);
        assert_eq!(g.splits[2..], [0.0, 0.0]);
        assert!(fit(&camera(), 1.0, Vec3::ZERO, &settings(10.0, 2), 256).is_none());
    }

    #[test]
    fn the_blend_band_is_inside_the_next_cascade() {
        // A thin orthographic view along -Z, lit from the side: each slice's
        // sphere is set by its length, so the band before it is outside the
        // sphere unless the cascade is fitted from the band's start.
        let camera =
            Camera::orthographic(0.1, 0.0, 100.0).looking_at(Vec3::ZERO, Vec3::NEG_Z, Vec3::Y);
        let settings = ShadowSettings {
            distance: 40.0,
            cascades: 4,
            split_lambda: 0.0,
            cascade_blend: 0.5,
            ..ShadowSettings::default()
        };
        let cascades = fit(&camera, 1.0, Vec3::X, &settings, 1024).unwrap();
        assert_eq!(cascades.fits.map(|f| f.end), [10.0, 20.0, 30.0, 40.0]);
        for i in 1..4 {
            // The previous cascade blends into this one from 5 units before
            // its start.
            let start = cascades.fits[i - 1].end;
            for depth in [start - 4.9, start, cascades.fits[i].end] {
                let p = Vec3::new(0.0, 0.0, -depth);
                assert!(inside(&cascades, i, p), "cascade {i}, depth {depth}");
            }
        }
    }

    #[test]
    fn the_first_blend_band_is_measured_from_depth_zero() {
        // With the near plane away from 0, the shader still blends the first
        // cascade over `cascade_blend` of `[0, end]`: the second cascade
        // must cover that band.
        let camera =
            Camera::orthographic(0.1, 1.0, 100.0).looking_at(Vec3::ZERO, Vec3::NEG_Z, Vec3::Y);
        let settings = ShadowSettings {
            distance: 40.0,
            cascades: 4,
            split_lambda: 0.0,
            cascade_blend: 0.5,
            ..ShadowSettings::default()
        };
        let cascades = fit(&camera, 1.0, Vec3::X, &settings, 1024).unwrap();
        let end = cascades.fits[0].end;
        let band_start = end * (1.0 - settings.cascade_blend);
        for depth in [band_start + 0.01, end] {
            let p = Vec3::new(0.0, 0.0, -depth);
            assert!(inside(&cascades, 1, p), "depth {depth}");
        }
    }

    #[test]
    fn cascades_snap_to_whole_texels() {
        let settings = settings(20.0, 3);
        let direction = Vec3::new(-0.3, -1.0, -0.2);
        let a = fit(&camera(), 1.0, direction, &settings, 512).unwrap();
        // Move the camera by a fraction of a texel: each layer moves by
        // whole texels or not at all, so texel centres stay put.
        let mut moved = camera();
        moved.transform.translation += Vec3::new(a.fits[0].texel * 0.3, 0.0, 0.0);
        let b = fit(&moved, 1.0, direction, &settings, 512).unwrap();
        let p = Vec3::new(0.25, 0.1, -0.4);
        for i in 0..3 {
            let (pa, pb) = (
                a.fits[i].view_proj.project_point3(p),
                b.fits[i].view_proj.project_point3(p),
            );
            let texels = (pa - pb).truncate() * 0.5 * 512.0;
            assert!(
                (texels.x - texels.x.round()).abs() < 1e-2
                    && (texels.y - texels.y.round()).abs() < 1e-2,
                "cascade {i}: {texels}"
            );
        }
    }
}
