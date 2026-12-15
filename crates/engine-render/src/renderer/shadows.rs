//! The directional light's shadow map: fitting it to the view, choosing
//! the casters and drawing them depth-only.
//!
//! The shadow map is bound with a comparison sampler at `@group(3)` of every
//! material pipeline; the prelude's `directional_shadow` reads it. Without
//! shadows a 1×1 placeholder is bound and `FrameGlobals::shadow_params.x` is
//! 0, so the lookup returns "lit" without sampling.

use std::collections::HashMap;

use engine_core::glam::camera::rh::proj::directx as rh_zo;
use engine_core::glam::{Mat4, Vec3, Vec4};
use engine_core::{Aabb, Camera, Frustum, Projection};

use super::mirrors::Mirrors;
use super::shared::create_buffer;
use crate::material::{CullMode, FrontFace, RenderState};
use crate::pipeline::{self, MeshLayoutKey};
use crate::scene::{MeshUsage, Scene, ShadowSettings};
use crate::uniforms::INSTANCE_ATTRIBUTES;
use crate::upload::UploadQueue;

/// Format of the shadow map.
pub(super) const SHADOW_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

/// Accepted shadow map sizes.
pub(super) const SHADOW_SIZE_RANGE: std::ops::RangeInclusive<u32> = 16..=8192;

/// Casters may sit this many receiver-sphere radii beyond the sphere,
/// towards the light.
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

/// Where the frame's shadow map looks.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ShadowFit {
    /// Clip-from-world matrix of the shadow map.
    pub view_proj: Mat4,
    /// Width of one shadow-map texel in world units.
    pub texel: f32,
    /// Depth range of the shadow map in world units.
    pub depth_range: f32,
}

impl ShadowFit {
    /// `FrameGlobals::shadow_params` for this fit.
    pub(crate) fn params(&self, settings: &ShadowSettings, size: u32) -> [f32; 4] {
        [
            1.0,
            1.0 / size as f32,
            settings.normal_bias * self.texel,
            settings.depth_bias * self.texel / self.depth_range,
        ]
    }
}

/// Fits the shadow map of a light travelling along `direction` to the part
/// of `camera`'s view nearer than `settings.distance`: an orthographic box
/// around the bounding sphere of that part, its centre snapped to whole
/// texels (so the map does not shimmer as the camera moves), reaching
/// [`CASTER_REACH`] radii further towards the light. `None` for a degenerate
/// camera or direction.
pub(crate) fn fit(
    camera: &Camera,
    aspect: f32,
    direction: Vec3,
    settings: &ShadowSettings,
    size: u32,
) -> Option<ShadowFit> {
    let direction = direction.try_normalize()?;
    // Half the view's height at distance z is `base + slope * z`.
    let (near, far, base, slope) = match camera.projection {
        Projection::Perspective { fov_y, near, far } => (near, far, 0.0, (fov_y * 0.5).tan()),
        Projection::Orthographic { height, near, far } => (near, far, height * 0.5, 0.0),
    };
    let far = far.min(settings.distance).max(near);
    let world_from_view = camera.view_matrix().inverse();
    let mut corners = Vec::with_capacity(8);
    for z in [near, far] {
        let h = base + slope * z;
        let w = h * aspect;
        for (x, y) in [(-w, -h), (w, -h), (w, h), (-w, h)] {
            corners.push(world_from_view.transform_point3(Vec3::new(x, y, -z)));
        }
    }
    let centre = corners.iter().copied().sum::<Vec3>() / corners.len() as f32;
    let radius = corners
        .iter()
        .map(|c| c.distance(centre))
        .fold(0.0_f32, f32::max);
    // Rounded up so small changes of the view do not resize the box.
    let radius = (radius * 16.0).ceil() / 16.0;
    if !(radius.is_finite() && radius > 0.0 && centre.is_finite()) {
        return None;
    }

    let light_view = light_view(direction);
    let c = light_view.transform_point3(centre);
    let texel = 2.0 * radius / size as f32;
    let (cx, cy) = ((c.x / texel).floor() * texel, (c.y / texel).floor() * texel);
    // The light looks down -Z: towards the light is +Z in light space.
    let towards_light = c.z + radius * (1.0 + CASTER_REACH);
    let away = c.z - radius;
    let projection = rh_zo::orthographic(
        cx - radius,
        cx + radius,
        cy - radius,
        cy + radius,
        -towards_light,
        -away,
    );
    Some(ShadowFit {
        view_proj: projection * light_view,
        texel,
        depth_range: towards_light - away,
    })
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

/// One shadow draw: a node's instances.
#[derive(Clone, Copy, Debug)]
pub(super) struct ShadowDraw {
    pub pipeline: u32,
    pub mesh: u32,
    pub node: u32,
    pub instances: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct PipelineKey {
    mesh_layout: u32,
    cull: CullMode,
    front_face: FrontFace,
}

/// The shadow map and what draws into it. Created when shadows are first
/// used; dropped with the device.
pub(super) struct ShadowMap {
    size: u32,
    view: wgpu::TextureView,
    uniform: wgpu::Buffer,
    pass_group: wgpu::BindGroup,
    pipeline_layout: wgpu::PipelineLayout,
    module: wgpu::ShaderModule,
    keys: HashMap<PipelineKey, u32>,
    pipelines: Vec<wgpu::RenderPipeline>,
    /// `@group(3)` of material pipelines with this map bound.
    pub(super) receive_group: wgpu::BindGroup,
}

impl ShadowMap {
    pub(super) fn new(
        device: &wgpu::Device,
        size: u32,
        receive_layout: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
    ) -> Self {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("engine shadow map"),
            size: wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: SHADOW_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let uniform = create_buffer(
            device,
            "engine shadow pass",
            64,
            wgpu::BufferUsages::UNIFORM,
        );
        let pass_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("engine shadow pass"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(64),
                },
                count: None,
            }],
        });
        let pass_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("engine shadow pass"),
            layout: &pass_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform.as_entire_binding(),
            }],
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
        let receive_group = receive_group(device, receive_layout, &view, sampler);
        Self {
            size,
            view,
            uniform,
            pass_group,
            pipeline_layout,
            module,
            keys: HashMap::new(),
            pipelines: Vec::new(),
            receive_group,
        }
    }

    pub(super) fn size(&self) -> u32 {
        self.size
    }

    /// The depth-only pipeline for a mesh layout and material state.
    pub(super) fn pipeline(
        &mut self,
        device: &wgpu::Device,
        mesh_layout: u32,
        mesh: &MeshLayoutKey,
        state: &RenderState,
    ) -> Option<u32> {
        let key = PipelineKey {
            mesh_layout,
            cull: state.cull,
            front_face: state.front_face,
        };
        if let Some(&id) = self.keys.get(&key) {
            return Some(id);
        }
        let position = mesh
            .layout
            .find(engine_core::mesh::VertexSemantic::Position)?;
        let attributes = [wgpu::VertexAttribute {
            format: crate::convert::vertex_format(position.format),
            offset: u64::from(position.offset),
            shader_location: 0,
        }];
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("engine shadow caster"),
            layout: Some(&self.pipeline_layout),
            vertex: wgpu::VertexState {
                module: &self.module,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[
                    Some(wgpu::VertexBufferLayout {
                        array_stride: u64::from(mesh.layout.stride),
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &attributes,
                    }),
                    Some(wgpu::VertexBufferLayout {
                        array_stride: crate::uniforms::INSTANCE_STRIDE,
                        step_mode: wgpu::VertexStepMode::Instance,
                        attributes: &INSTANCE_ATTRIBUTES[..4],
                    }),
                ],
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
            fragment: None,
            multiview_mask: None,
            cache: None,
        });
        let id = self.pipelines.len() as u32;
        self.pipelines.push(pipeline);
        self.keys.insert(key, id);
        Some(id)
    }

    /// Records the shadow pass: clears the map and draws `draws` (sorted by
    /// pipeline and mesh) with their instances starting at
    /// `first_instance` in `instances`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uploads: &mut UploadQueue,
        view_proj: &Mat4,
        draws: &[ShadowDraw],
        mirrors: &Mirrors,
        instances: &wgpu::Buffer,
        instance_bytes: std::ops::Range<u64>,
    ) -> Result<u32, crate::error::RenderError> {
        uploads.stage_buffer(
            &self.uniform,
            0,
            bytemuck::bytes_of(&view_proj.to_cols_array()),
        )?;
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("engine shadow pass"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.view,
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
        if draws.is_empty() {
            return Ok(0);
        }
        pass.set_bind_group(0, Some(&self.pass_group), &[]);
        pass.set_vertex_buffer(1, instances.slice(instance_bytes));
        let mut calls = 0;
        let mut first = 0u32;
        let mut i = 0;
        while i < draws.len() {
            let (pipeline, mesh) = (draws[i].pipeline, draws[i].mesh);
            let mut count = 0;
            while i < draws.len() && draws[i].pipeline == pipeline && draws[i].mesh == mesh {
                count += draws[i].instances;
                i += 1;
            }
            let range = first..first + count;
            first += count;
            let (Some(p), Some(Some(m))) = (
                self.pipelines.get(pipeline as usize),
                mirrors.meshes.get(mesh as usize),
            ) else {
                continue;
            };
            pass.set_pipeline(p);
            pass.set_vertex_buffer(0, m.vertex.slice(..));
            if let Some((buffer, format)) = &m.index {
                pass.set_index_buffer(buffer.slice(..), *format);
                pass.draw_indexed(0..m.element_count, 0, range);
            } else {
                pass.draw(0..m.element_count, range);
            }
            calls += 1;
        }
        Ok(calls)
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
                    view_dimension: wgpu::TextureViewDimension::D2,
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

/// A `@group(3)` bind group of `view`.
pub(super) fn receive_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    view: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("engine shadow receive"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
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
            texture_binding_view_dimension: None,
        })
        .create_view(&wgpu::TextureViewDescriptor::default())
}

/// Whether a node with these bounds can cast into the shadow map.
pub(super) fn may_cast(light_frustum: &Frustum, bounds: Option<&Aabb>) -> bool {
    bounds.is_none_or(|b| light_frustum.intersects_aabb(b))
}

/// The node's world bounds, when they are known (static, non-instanced).
pub(super) fn node_bounds(scene: &Scene, node: &crate::Node) -> Option<Aabb> {
    let entry = scene
        .meshes
        .get(node.mesh.index(), node.mesh.generation())?;
    (node.instances.is_none() && entry.info.usage == MeshUsage::Static)
        .then(|| entry.info.bounds.transformed(&node.transform))
}

impl super::Renderer {
    /// Prepares the frame's shadow map: fits it, (re)creates it at the
    /// requested size and collects the casters into `shadow_draws`, sorted
    /// by pipeline and mesh. `None` (and no shadows) when
    /// [`RenderSettings::shadow_map_size`](crate::RenderSettings) is 0 or
    /// the view cannot be fitted.
    pub(super) fn prepare_shadows(
        &mut self,
        device: &wgpu::Device,
        scene: &Scene,
        aspect: f32,
        stats: &mut super::RenderStats,
    ) -> Option<(ShadowFit, u32)> {
        self.shadow_draws.clear();
        let requested = self.settings.shadow_map_size;
        if requested == 0 {
            self.shadow_map = None;
            return None;
        }
        let size = requested
            .clamp(*SHADOW_SIZE_RANGE.start(), *SHADOW_SIZE_RANGE.end())
            .min(device.limits().max_texture_dimension_2d);
        let settings = scene.shadows();
        let fit = fit(
            scene.camera(),
            aspect,
            scene.directional().direction,
            settings,
            size,
        )?;
        let core = self.core.as_ref()?;
        if self.shadow_map.as_ref().is_none_or(|m| m.size() != size) {
            self.shadow_map = Some(ShadowMap::new(
                device,
                size,
                &core.shadow_layout,
                &core.shadow_sampler,
            ));
        }
        let map = self.shadow_map.as_mut()?;
        let light_frustum = Frustum::from_view_projection(&fit.view_proj);
        for (index, _generation, node) in scene.nodes.iter() {
            let instances = node.instance_count() as u32;
            if !node.visible || !node.cast_shadows || instances == 0 {
                continue;
            }
            let Some(Some(material)) = self
                .mirrors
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
            let Some(mesh) = super::mirrors::lookup(
                &self.mirrors.meshes,
                node.mesh.index(),
                node.mesh.generation(),
                |m| m.generation,
            ) else {
                continue;
            };
            let Some(layout) = self.pipelines.mesh_layout(mesh.mesh_layout) else {
                continue;
            };
            if !layout.topology.is_triangles()
                || !may_cast(&light_frustum, node_bounds(scene, node).as_ref())
            {
                continue;
            }
            let Some(pipeline) = map.pipeline(device, mesh.mesh_layout, layout, &gpu.state) else {
                continue;
            };
            self.shadow_draws.push(ShadowDraw {
                pipeline,
                mesh: node.mesh.index(),
                node: index,
                instances,
            });
        }
        self.shadow_draws.sort_by_key(|d| (d.pipeline, d.mesh));
        stats.shadow_casters = self.shadow_draws.len() as u32;
        Some((fit, size))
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

    #[test]
    fn the_fit_covers_the_view_up_to_the_distance() {
        let settings = ShadowSettings {
            distance: 10.0,
            ..ShadowSettings::default()
        };
        let camera = camera();
        let fit = fit(&camera, 1.5, Vec3::new(-0.3, -1.0, -0.2), &settings, 1024).unwrap();
        let inside = |p: Vec3| {
            let c = fit.view_proj.project_point3(p);
            c.x.abs() <= 1.0 && c.y.abs() <= 1.0 && (0.0..=1.0).contains(&c.z)
        };
        // Points the camera sees, nearer than the distance.
        for p in [
            Vec3::ZERO,
            Vec3::new(1.0, 0.0, -2.0),
            Vec3::new(0.0, 2.0, 4.5),
        ] {
            assert!(inside(p), "{p}");
        }
        // A caster above the scene, towards the light, still projects in.
        assert!(inside(Vec3::new(0.3, 6.0, 0.2)));
        // Far behind the distance: out.
        assert!(!inside(Vec3::new(0.0, -40.0, -60.0)));
        let p = fit.params(&settings, 1024);
        assert_eq!(p[0], 1.0);
        assert!(p[2] > 0.0 && p[3] > 0.0);
    }

    #[test]
    fn the_fit_snaps_to_whole_texels() {
        let settings = ShadowSettings::default();
        let direction = Vec3::new(-0.3, -1.0, -0.2);
        let a = fit(&camera(), 1.0, direction, &settings, 512).unwrap();
        // Move the camera by a fraction of a texel: the map moves by whole
        // texels or not at all, so texel centres stay put.
        let mut moved = camera();
        moved.transform.translation += Vec3::new(a.texel * 0.3, 0.0, 0.0);
        let b = fit(&moved, 1.0, direction, &settings, 512).unwrap();
        let p = Vec3::new(0.25, 0.1, -0.4);
        let (pa, pb) = (a.view_proj.project_point3(p), b.view_proj.project_point3(p));
        let texels = (pa - pb).truncate() * 0.5 * 512.0;
        assert!(
            (texels.x - texels.x.round()).abs() < 1e-2
                && (texels.y - texels.y.round()).abs() < 1e-2,
            "{texels}"
        );
        assert!(fit(&camera(), 1.0, Vec3::ZERO, &settings, 512).is_none());
    }
}
