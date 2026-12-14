//! Building blocks for application GPU work inside frame hooks:
//! [`FullscreenPass`] (post-processing) and [`ComputeTask`] (compute
//! dispatches).

use crate::error::ShaderError;
use crate::hooks::FrameContext;
use crate::renderer::needs_manual_srgb;
use crate::scope;
use crate::shader::{find_entry, validate_wgsl, validate_wgsl_with_info};

/// WGSL prepended to every [`FullscreenPass`] fragment shader: the vertex
/// entry point `vs_fullscreen` (one triangle covering the target, no vertex
/// buffer) and its output struct `FullscreenVertex { position, uv }` with
/// `uv` in 0..1, origin top-left.
pub const FULLSCREEN_VERTEX_WGSL: &str = "
struct FullscreenVertex {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_fullscreen(@builtin(vertex_index) index: u32) -> FullscreenVertex {
    let uv = vec2<f32>(f32((index << 1u) & 2u), f32(index & 2u));
    var out: FullscreenVertex;
    out.position = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
    out.uv = uv;
    return out;
}
";

/// WGSL output helpers injected by [`FullscreenPass`] after
/// [`FULLSCREEN_VERTEX_WGSL`] and before the fragment source:
///
/// * `FULLSCREEN_ENCODE_SRGB: bool` — a constant the pass defines per
///   target format: `true` when the target is a UNORM display format
///   without an sRGB view (the same rule as the built-in material shaders,
///   [`needs_manual_srgb`]), so the shader must
///   apply the sRGB transfer function itself; `false` for sRGB and float
///   targets.
/// * `fullscreen_linear_to_srgb(c: vec3<f32>) -> vec3<f32>` — the sRGB
///   transfer function (input clamped to 0..1).
/// * `fullscreen_output(color: vec4<f32>) -> vec4<f32>` — takes a *linear*
///   colour and returns what the fragment shader must write for the
///   current target: sRGB-encoded when `FULLSCREEN_ENCODE_SRGB`, unchanged
///   otherwise. Return `fullscreen_output(linear)` from the fragment entry
///   point and the pass displays the same colours on sRGB and non-sRGB
///   targets.
///
/// The constant's definition (`const FULLSCREEN_ENCODE_SRGB: bool = …;`)
/// is not part of this string; the pass prepends it.
pub const FULLSCREEN_OUTPUT_WGSL: &str = "
fn fullscreen_linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let x = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    let low = x * 12.92;
    let high = 1.055 * pow(x, vec3<f32>(1.0 / 2.4)) - vec3<f32>(0.055);
    return select(high, low, x <= vec3<f32>(0.0031308));
}

fn fullscreen_output(color: vec4<f32>) -> vec4<f32> {
    if FULLSCREEN_ENCODE_SRGB {
        return vec4<f32>(fullscreen_linear_to_srgb(color.rgb), color.a);
    }
    return color;
}
";

/// The complete WGSL a [`FullscreenPass`] compiles for one value of
/// `FULLSCREEN_ENCODE_SRGB`.
fn pass_source(fragment_wgsl: &str, encode_srgb: bool) -> String {
    format!(
        "const FULLSCREEN_ENCODE_SRGB: bool = {encode_srgb};\n\
         {FULLSCREEN_VERTEX_WGSL}\n{FULLSCREEN_OUTPUT_WGSL}\n{fragment_wgsl}"
    )
}

/// Description of a [`FullscreenPass`].
#[derive(Clone, Debug)]
pub struct FullscreenPassDesc<'a> {
    /// Debug label (also used in error messages).
    pub label: &'a str,
    /// WGSL containing the fragment entry point. It is appended to
    /// [`FULLSCREEN_VERTEX_WGSL`] and [`FULLSCREEN_OUTPUT_WGSL`], so it can
    /// take `FullscreenVertex` as input and should return
    /// `fullscreen_output(linear_colour)`.
    pub fragment_wgsl: &'a str,
    /// Fragment entry point; `None` = `fs_main` or the only fragment entry.
    pub fragment_entry: Option<&'a str>,
    /// The first output format: its pipeline is created (and checked) by
    /// [`FullscreenPass::new`]. Other formats get their own pipeline the
    /// first time the pass draws into them.
    pub format: wgpu::TextureFormat,
    /// Blend state (`None` = replace).
    pub blend: Option<wgpu::BlendState>,
    /// Explicit bind group layouts (e.g. including
    /// [`FrameContext::frame_globals_layout`](crate::FrameContext)); `None`
    /// derives them from the shader (fragment visibility; a float texture
    /// sampled with a sampler is filterable, one only loaded is not;
    /// storage textures need explicit layouts).
    pub bind_group_layouts: Option<&'a [&'a wgpu::BindGroupLayout]>,
}

/// One target format's pipeline (or why it could not be created).
#[derive(Debug)]
struct FormatPipeline {
    format: wgpu::TextureFormat,
    pipeline: Result<wgpu::RenderPipeline, ShaderError>,
}

/// A fullscreen-triangle render pass (no vertex buffer, no depth), the
/// building block for post-processing.
///
/// # Output encoding
///
/// The pass owns the sRGB decision: it compiles the fragment shader with
/// the helpers of [`FULLSCREEN_OUTPUT_WGSL`] and keeps one pipeline per
/// target format, defining `FULLSCREEN_ENCODE_SRGB` for each. A shader that
/// returns `fullscreen_output(linear)` therefore writes correct colours to
/// sRGB and non-sRGB targets alike; the application generates no shader
/// variants and need not rebuild the pass when the output format changes.
///
/// # Bind groups
///
/// The bind group layouts are shared by every format's pipeline, so a bind
/// group made with [`FullscreenPass::bind_group_layout`] works for all of
/// them. [`FullscreenPass::bind_group`] caches one bind group under a key,
/// typically
/// [`FrameContext::scene_color_generation`](crate::FrameContext::scene_color_generation),
/// so a post pass re-creates it only when the scene colour view changes.
///
/// A pass belongs to the device it was created with; create a new one
/// after device loss.
#[derive(Debug)]
pub struct FullscreenPass {
    label: String,
    fragment_wgsl: String,
    entry: String,
    blend: Option<wgpu::BlendState>,
    group_layouts: Vec<wgpu::BindGroupLayout>,
    layout: wgpu::PipelineLayout,
    /// Shader modules without (`[0]`) and with (`[1]`) the sRGB encode.
    modules: [Option<wgpu::ShaderModule>; 2],
    pipelines: Vec<FormatPipeline>,
    bind_group: Option<(u64, wgpu::BindGroup)>,
    bind_groups_created: u64,
}

fn device_error(name: &str, message: String) -> ShaderError {
    ShaderError::Device {
        name: name.to_owned(),
        message,
    }
}

fn pipeline_layout(
    device: &wgpu::Device,
    label: &str,
    layouts: Option<&[&wgpu::BindGroupLayout]>,
) -> Option<wgpu::PipelineLayout> {
    layouts.map(|layouts| {
        let layouts: Vec<Option<&wgpu::BindGroupLayout>> =
            layouts.iter().map(|l| Some(*l)).collect();
        device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(label),
            bind_group_layouts: &layouts,
            immediate_size: 0,
        })
    })
}

/// Globals whose texture is sampled through a sampler somewhere in the
/// module (`None` if a sampled image cannot be traced to a global, e.g.
/// one passed as a function argument: then every float texture counts as
/// sampled).
fn sampled_globals(module: &naga::Module) -> Option<Vec<naga::Handle<naga::GlobalVariable>>> {
    let mut sampled = Vec::new();
    let functions = module
        .functions
        .iter()
        .map(|(_, f)| f)
        .chain(module.entry_points.iter().map(|e| &e.function));
    for function in functions {
        for (_, expression) in function.expressions.iter() {
            if let naga::Expression::ImageSample { image, .. } = expression {
                match function.expressions[*image] {
                    naga::Expression::GlobalVariable(global) => sampled.push(global),
                    _ => return None,
                }
            }
        }
    }
    Some(sampled)
}

/// The binding type wgpu would derive for a global of the fragment stage.
fn binding_type(
    module: &naga::Module,
    variable: &naga::GlobalVariable,
    filterable: bool,
) -> Result<wgpu::BindingType, String> {
    let inner = &module.types[variable.ty].inner;
    let view_dimension = |dim: naga::ImageDimension, arrayed: bool| match (dim, arrayed) {
        (naga::ImageDimension::D1, _) => wgpu::TextureViewDimension::D1,
        (naga::ImageDimension::D2, false) => wgpu::TextureViewDimension::D2,
        (naga::ImageDimension::D2, true) => wgpu::TextureViewDimension::D2Array,
        (naga::ImageDimension::D3, _) => wgpu::TextureViewDimension::D3,
        (naga::ImageDimension::Cube, false) => wgpu::TextureViewDimension::Cube,
        (naga::ImageDimension::Cube, true) => wgpu::TextureViewDimension::CubeArray,
    };
    match (variable.space, inner) {
        (naga::AddressSpace::Uniform, _) | (naga::AddressSpace::Storage { .. }, _) => {
            let ty = match variable.space {
                naga::AddressSpace::Storage { access } => wgpu::BufferBindingType::Storage {
                    read_only: !access.contains(naga::StorageAccess::STORE),
                },
                _ => wgpu::BufferBindingType::Uniform,
            };
            Ok(wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: std::num::NonZeroU64::new(u64::from(inner.size(module.to_ctx()))),
            })
        }
        (_, naga::TypeInner::Sampler { comparison }) => {
            Ok(wgpu::BindingType::Sampler(if *comparison {
                wgpu::SamplerBindingType::Comparison
            } else {
                wgpu::SamplerBindingType::Filtering
            }))
        }
        (
            _,
            naga::TypeInner::Image {
                dim,
                arrayed,
                class,
            },
        ) => {
            let view_dimension = view_dimension(*dim, *arrayed);
            let (sample_type, multisampled) = match class {
                naga::ImageClass::Sampled { kind, multi } => (
                    match kind {
                        naga::ScalarKind::Sint => wgpu::TextureSampleType::Sint,
                        naga::ScalarKind::Uint => wgpu::TextureSampleType::Uint,
                        _ => wgpu::TextureSampleType::Float { filterable },
                    },
                    *multi,
                ),
                naga::ImageClass::Depth { multi } => (wgpu::TextureSampleType::Depth, *multi),
                _ => {
                    return Err(
                        "storage and external textures need explicit bind group layouts".to_owned(),
                    )
                }
            };
            Ok(wgpu::BindingType::Texture {
                sample_type,
                view_dimension,
                multisampled,
            })
        }
        _ => Err("this resource type needs explicit bind group layouts".to_owned()),
    }
}

/// Derives the bind group layouts of the fragment entry point
/// `entry_index`, as wgpu would for an automatic layout, but as ordinary
/// layouts that every format's pipeline can share.
fn derive_layouts(
    device: &wgpu::Device,
    label: &str,
    module: &naga::Module,
    info: &naga::valid::ModuleInfo,
    entry_index: usize,
) -> Result<Vec<wgpu::BindGroupLayout>, ShaderError> {
    let uses = info.get_entry_point(entry_index);
    let sampled = sampled_globals(module);
    let mut groups: Vec<Vec<wgpu::BindGroupLayoutEntry>> = Vec::new();
    for (handle, variable) in module.global_variables.iter() {
        let Some(binding) = &variable.binding else {
            continue;
        };
        if uses[handle].is_empty() {
            continue;
        }
        let filterable = sampled.as_ref().is_none_or(|s| s.contains(&handle));
        let ty = binding_type(module, variable, filterable).map_err(|message| {
            ShaderError::Interface {
                name: label.to_owned(),
                message: format!(
                    "@group({}) @binding({}): {message}",
                    binding.group, binding.binding
                ),
            }
        })?;
        let group = binding.group as usize;
        if groups.len() <= group {
            groups.resize_with(group + 1, Vec::new);
        }
        groups[group].push(wgpu::BindGroupLayoutEntry {
            binding: binding.binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty,
            count: None,
        });
    }
    Ok(groups
        .iter()
        .map(|entries| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries,
            })
        })
        .collect())
}

impl FullscreenPass {
    /// Validates the shader on the CPU, derives (or takes) the bind group
    /// layouts and creates the pipeline for `desc.format`. Invalid WGSL or
    /// a pipeline the device rejects is an error, not a panic.
    pub fn new(device: &wgpu::Device, desc: &FullscreenPassDesc<'_>) -> Result<Self, ShaderError> {
        let source = pass_source(desc.fragment_wgsl, false);
        let (module, info) = validate_wgsl_with_info(desc.label, &source)?;
        let missing = || ShaderError::MissingEntryPoint {
            name: desc.label.to_owned(),
            stage: desc.fragment_entry.unwrap_or("fragment").to_owned(),
        };
        let entry = match desc.fragment_entry {
            Some(name) => module
                .entry_points
                .iter()
                .find(|e| e.stage == naga::ShaderStage::Fragment && e.name == name),
            None => find_entry(&module, naga::ShaderStage::Fragment, "fs_main")
                .map_err(|()| missing())?,
        }
        .ok_or_else(missing)?
        .name
        .clone();
        let entry_index = module
            .entry_points
            .iter()
            .position(|e| e.stage == naga::ShaderStage::Fragment && e.name == entry)
            .ok_or_else(missing)?;
        let ((group_layouts, layout), error) = scope::capture(device, || {
            let group_layouts = match desc.bind_group_layouts {
                Some(layouts) => Ok(layouts.iter().map(|l| (*l).clone()).collect()),
                None => derive_layouts(device, desc.label, &module, &info, entry_index),
            };
            let layout = group_layouts.as_ref().ok().map(|layouts: &Vec<_>| {
                let refs: Vec<&wgpu::BindGroupLayout> = layouts.iter().collect();
                pipeline_layout(device, desc.label, Some(&refs))
            });
            (group_layouts, layout.flatten())
        });
        if let Some(message) = error {
            return Err(device_error(desc.label, message));
        }
        let group_layouts = group_layouts?;
        let layout = layout.ok_or_else(|| device_error(desc.label, "no pipeline layout".into()))?;
        let mut pass = Self {
            label: desc.label.to_owned(),
            fragment_wgsl: desc.fragment_wgsl.to_owned(),
            entry,
            blend: desc.blend,
            group_layouts,
            layout,
            modules: [None, None],
            pipelines: Vec::new(),
            bind_group: None,
            bind_groups_created: 0,
        };
        pass.prepare(device, desc.format)?;
        Ok(pass)
    }

    /// Returns the pipeline for target `format`, creating it (and, the
    /// first time a format needs the other sRGB variant, its shader
    /// module) if needed. A format whose pipeline the device rejected
    /// keeps returning that error without retrying.
    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
    ) -> Result<&wgpu::RenderPipeline, ShaderError> {
        let index = match self.pipelines.iter().position(|p| p.format == format) {
            Some(index) => index,
            None => {
                let pipeline = self.create_pipeline(device, format);
                self.pipelines.push(FormatPipeline { format, pipeline });
                self.pipelines.len() - 1
            }
        };
        self.pipelines[index]
            .pipeline
            .as_ref()
            .map_err(Clone::clone)
    }

    fn create_pipeline(
        &mut self,
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
    ) -> Result<wgpu::RenderPipeline, ShaderError> {
        let encode = needs_manual_srgb(format);
        let label = self.label.as_str();
        let (pipeline, error) = scope::capture(device, || {
            let module = self.modules[usize::from(encode)].get_or_insert_with(|| {
                let source = pass_source(&self.fragment_wgsl, encode);
                device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some(label),
                    source: wgpu::ShaderSource::Wgsl(source.into()),
                })
            });
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&self.layout),
                vertex: wgpu::VertexState {
                    module,
                    entry_point: Some("vs_fullscreen"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module,
                    entry_point: Some(&self.entry),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: self.blend,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        });
        match error {
            None => Ok(pipeline),
            Some(message) => {
                // A module that failed to compile is not kept.
                self.modules[usize::from(encode)] = None;
                Err(device_error(label, message))
            }
        }
    }

    /// The layout of bind group `index`, shared by the pipelines of every
    /// target format (`None` past the last group).
    pub fn bind_group_layout(&self, index: u32) -> Option<&wgpu::BindGroupLayout> {
        self.group_layouts.get(index as usize)
    }

    /// The target formats that have a pipeline (or a failed attempt), in
    /// the order they were first used.
    pub fn formats(&self) -> impl Iterator<Item = wgpu::TextureFormat> + '_ {
        self.pipelines.iter().map(|p| p.format)
    }

    /// The pipeline of target `format`, if it was created.
    pub fn pipeline(&self, format: wgpu::TextureFormat) -> Option<&wgpu::RenderPipeline> {
        self.pipelines
            .iter()
            .find(|p| p.format == format)
            .and_then(|p| p.pipeline.as_ref().ok())
    }

    /// The cached bind group if it was made under `key`, otherwise the one
    /// `create` makes (it gets the pass, for
    /// [`FullscreenPass::bind_group_layout`]), which replaces it in the
    /// cache. Use a key that changes exactly when a bound resource does,
    /// e.g.
    /// [`FrameContext::scene_color_generation`](crate::FrameContext::scene_color_generation)
    /// for a group that binds
    /// [`FrameContext::scene_color`](crate::FrameContext::scene_color).
    /// Returns a handle to the group (cloning a bind group is cheap).
    pub fn bind_group(
        &mut self,
        key: u64,
        create: impl FnOnce(&Self) -> wgpu::BindGroup,
    ) -> wgpu::BindGroup {
        if let Some((cached, group)) = &self.bind_group {
            if *cached == key {
                return group.clone();
            }
        }
        let group = create(self);
        self.bind_groups_created += 1;
        self.bind_group = Some((key, group.clone()));
        group
    }

    /// How many times [`FullscreenPass::bind_group`] had to create its
    /// bind group.
    pub fn bind_groups_created(&self) -> u64 {
        self.bind_groups_created
    }

    /// Records the pass into `target` (of `format`): binds `bind_groups` at
    /// groups 0.. and draws the fullscreen triangle, clearing first if
    /// `clear` is `Some`. Creates the format's pipeline on first use.
    pub fn draw(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        format: wgpu::TextureFormat,
        bind_groups: &[&wgpu::BindGroup],
        clear: Option<wgpu::Color>,
    ) -> Result<(), ShaderError> {
        let pipeline = self.prepare(device, format)?;
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("fullscreen pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: clear.map_or(wgpu::LoadOp::Load, wgpu::LoadOp::Clear),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(pipeline);
        for (i, group) in bind_groups.iter().enumerate() {
            pass.set_bind_group(i as u32, Some(*group), &[]);
        }
        pass.draw(0..3, 0..1);
        Ok(())
    }

    /// [`FullscreenPass::draw`] into the frame's final output
    /// (`ctx.output_view` in `ctx.output_format`), the usual last step of
    /// [`FrameHooks::after_main_pass`](crate::FrameHooks::after_main_pass).
    pub fn draw_to_output(
        &mut self,
        ctx: &mut FrameContext<'_>,
        bind_groups: &[&wgpu::BindGroup],
        clear: Option<wgpu::Color>,
    ) -> Result<(), ShaderError> {
        self.draw(
            ctx.device,
            ctx.encoder,
            ctx.output_view,
            ctx.output_format,
            bind_groups,
            clear,
        )
    }
}

/// A compute pipeline built from WGSL, dispatched from a frame hook.
#[derive(Debug)]
pub struct ComputeTask {
    pipeline: wgpu::ComputePipeline,
    label: String,
}

impl ComputeTask {
    /// Validates `wgsl` on the CPU and creates a compute pipeline for
    /// `entry_point`. `bind_group_layouts` = `None` derives the layouts
    /// from the shader.
    pub fn new(
        device: &wgpu::Device,
        label: &str,
        wgsl: &str,
        entry_point: &str,
        bind_group_layouts: Option<&[&wgpu::BindGroupLayout]>,
    ) -> Result<Self, ShaderError> {
        let module = validate_wgsl(label, wgsl)?;
        if !module
            .entry_points
            .iter()
            .any(|e| e.stage == naga::ShaderStage::Compute && e.name == entry_point)
        {
            return Err(ShaderError::MissingEntryPoint {
                name: label.to_owned(),
                stage: entry_point.to_owned(),
            });
        }
        let (pipeline, error) = scope::capture(device, || {
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(wgsl.into()),
            });
            let layout = pipeline_layout(device, label, bind_group_layouts);
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: layout.as_ref(),
                module: &shader,
                entry_point: Some(entry_point),
                compilation_options: Default::default(),
                cache: None,
            })
        });
        if let Some(message) = error {
            return Err(device_error(label, message));
        }
        Ok(Self {
            pipeline,
            label: label.to_owned(),
        })
    }

    /// The layout of bind group `index` (derived or explicit).
    pub fn bind_group_layout(&self, index: u32) -> wgpu::BindGroupLayout {
        self.pipeline.get_bind_group_layout(index)
    }

    /// The compute pipeline.
    pub fn pipeline(&self) -> &wgpu::ComputePipeline {
        &self.pipeline
    }

    /// Records one compute pass dispatching `workgroups` with
    /// `bind_groups` bound at groups 0...
    pub fn dispatch(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        bind_groups: &[&wgpu::BindGroup],
        workgroups: [u32; 3],
    ) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(&self.label),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        for (i, group) in bind_groups.iter().enumerate() {
            pass.set_bind_group(i as u32, Some(*group), &[]);
        }
        pass.dispatch_workgroups(workgroups[0], workgroups[1], workgroups[2]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fullscreen_vertex_prelude_validates() {
        let src = format!(
            "{FULLSCREEN_VERTEX_WGSL}
            @fragment fn fs_main(v: FullscreenVertex) -> @location(0) vec4<f32> {{
                return vec4<f32>(v.uv, 0.0, 1.0);
            }}"
        );
        let module = validate_wgsl("fullscreen", &src).unwrap();
        assert!(
            find_entry(&module, naga::ShaderStage::Vertex, "vs_fullscreen")
                .unwrap()
                .is_some()
        );
        assert!(!crate::shader::contains_private_var(FULLSCREEN_VERTEX_WGSL));
    }
}
