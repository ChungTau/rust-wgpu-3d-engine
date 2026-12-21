//! Pipeline keys, vertex-input planning and pipeline/bind-group-layout
//! creation.
//!
//! Pipelines are created on first use for a [`PipelineKey`] and cached;
//! nothing here runs per frame in the steady state.

use crate::renderer::precache::metrics::PipelineDevice;

use engine_core::{IndexFormat, PrimitiveTopology, VertexLayout};

use crate::convert;
use crate::handle::ShaderHandle;
use crate::material::{BlendMode, CullMode, DepthCompare, FrontFace, RenderState};
use crate::shader::{InputKind, MATERIAL_TEXTURE_SLOTS, ShaderInfo};
use crate::uniforms::{
    FRAME_GLOBALS_SIZE, INSTANCE_ATTRIBUTES, INSTANCE_FIRST_LOCATION, INSTANCE_STRIDE,
};

/// The colour/depth/sample configuration a pipeline renders into.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TargetKey {
    /// Colour attachment format.
    pub color: wgpu::TextureFormat,
    /// Depth attachment format, if any.
    pub depth: Option<wgpu::TextureFormat>,
    /// MSAA sample count.
    pub samples: u32,
    /// The main pass also has the two accumulation targets of
    /// order-independent transparency (`Rgba16Float` and `R16Float`, at
    /// colour attachments 1 and 2), see
    /// [`RenderSettings::order_independent_transparency`](crate::RenderSettings::order_independent_transparency).
    pub oit: bool,
}

/// Format of the main pass's colour sum target under order-independent
/// transparency.
pub(crate) const OIT_ACCUM_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// Format of the main pass's revealage target under order-independent
/// transparency.
pub(crate) const OIT_REVEAL_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R16Float;

/// The colour targets of a pipeline drawing into `target`: `main`, then,
/// under order-independent transparency, the accumulation targets, written
/// only when `accumulate` is set.
pub(crate) fn color_targets(
    target: &TargetKey,
    main: Option<wgpu::ColorTargetState>,
    accumulate: bool,
) -> Vec<Option<wgpu::ColorTargetState>> {
    let mut targets = vec![main];
    if target.oit {
        let write = if accumulate {
            wgpu::ColorWrites::ALL
        } else {
            wgpu::ColorWrites::empty()
        };
        let sum = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Add,
        };
        // dst × (1 − src): the product of the layers' 1 − alpha.
        let product = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::Zero,
            dst_factor: wgpu::BlendFactor::OneMinusSrc,
            operation: wgpu::BlendOperation::Add,
        };
        targets.push(Some(wgpu::ColorTargetState {
            format: OIT_ACCUM_FORMAT,
            blend: accumulate.then_some(wgpu::BlendState {
                color: sum,
                alpha: sum,
            }),
            write_mask: write,
        }));
        targets.push(Some(wgpu::ColorTargetState {
            format: OIT_REVEAL_FORMAT,
            blend: accumulate.then_some(wgpu::BlendState {
                color: product,
                alpha: product,
            }),
            write_mask: write,
        }));
    }
    targets
}

/// What occupies `@group(2)`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Group2Key {
    /// Nothing.
    None,
    /// `n` engine-bound read-only storage buffers.
    Buffers(u8),
    /// The private baked-lighting bindings.
    Baked(crate::scene::baked::BakedMode),
    /// The private optional surface effects.
    Surface(crate::renderer::surface_effects::Mode),
    /// An application-provided layout.
    Raw(wgpu::BindGroupLayout),
}

/// A mesh's vertex layout plus the primitive state that depends on it.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct MeshLayoutKey {
    pub layout: VertexLayout,
    pub topology: PrimitiveTopology,
    pub index_format: Option<IndexFormat>,
}

/// Private material module identity. The default uses the public shader module.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum CookedShaderKey {
    #[default]
    Public,
    PbrNormalXy,
    PbrEmissive,
    PbrNormalXyEmissive,
    PreviewScalar,
    PreviewScalarLoad,
    PreviewHeightLoad,
    PreviewDirectLoad,
    PreviewNormalXy,
    PreviewNormalXyLoad,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum MaterialLayout {
    Public,
    UnlitFiltered,
    Emissive,
    PreviewLoad,
}

impl MaterialLayout {
    pub(crate) fn for_shader(
        shader: ShaderHandle,
        shader_variant: CookedShaderKey,
        has_group2: bool,
    ) -> Self {
        if shader == ShaderHandle::UNLIT && shader_variant == CookedShaderKey::Public && !has_group2
        {
            Self::UnlitFiltered
        } else {
            shader_variant.layout()
        }
    }

    pub(crate) const fn texture_slots(self) -> usize {
        match self {
            Self::Public => MATERIAL_TEXTURE_SLOTS,
            Self::Emissive => 5,
            Self::UnlitFiltered | Self::PreviewLoad => 1,
        }
    }
}

impl CookedShaderKey {
    pub(crate) const fn layout(self) -> MaterialLayout {
        match self {
            Self::PbrEmissive | Self::PbrNormalXyEmissive => MaterialLayout::Emissive,
            Self::PreviewScalarLoad
            | Self::PreviewHeightLoad
            | Self::PreviewDirectLoad
            | Self::PreviewNormalXyLoad => MaterialLayout::PreviewLoad,
            _ => MaterialLayout::Public,
        }
    }
}

/// Group 3 contributes six sampled textures and two samplers to the fragment
/// stage that also reads the five material pairs.
pub(crate) fn supports_cooked_emissive(limits: &wgpu::Limits) -> bool {
    limits.max_bind_groups >= 4
        && limits.max_sampled_textures_per_shader_stage >= 11
        && limits.max_samplers_per_shader_stage >= 7
        && limits.max_bindings_per_bind_group >= 11
}

/// Everything a render pipeline depends on.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct PipelineKey {
    pub shader: ShaderHandle,
    pub cooked_shader: CookedShaderKey,
    /// Interned [`MeshLayoutKey`] id.
    pub mesh_layout: u32,
    pub state: RenderState,
    pub group2: Group2Key,
    pub target: TargetKey,
    /// Keep alpha blending sorted while matching the OIT color attachments.
    pub sorted_alpha: bool,
    /// The depth prepass variant: the vertex stage only, no colour target.
    pub depth_only: bool,
}

/// Bytes of the constant-attribute buffer bound at vertex slot 2:
/// zeros at 0, ones at 16, +Z at 32.
pub(crate) const DEFAULT_ATTRIBUTE_BYTES: [f32; 12] = [
    0.0, 0.0, 0.0, 0.0, //
    1.0, 1.0, 1.0, 1.0, //
    0.0, 0.0, 1.0, 0.0,
];
const DEFAULT_ZERO: u64 = 0;
const DEFAULT_ONE: u64 = 16;
const DEFAULT_UNIT_Z: u64 = 32;

/// How a shader's vertex inputs are fed from a mesh.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct VertexPlan {
    /// Mesh attributes the shader consumes (slot 0).
    pub mesh: Vec<wgpu::VertexAttribute>,
    /// Inputs the mesh lacks, read from the constant buffer (slot 2,
    /// stride 0): normal (location 1) = +Z, colour (location 3) = 1,
    /// everything else 0.
    pub defaults: Vec<wgpu::VertexAttribute>,
}

/// Matches shader inputs against a mesh layout.
pub(crate) fn plan_vertex_inputs(
    layout: &VertexLayout,
    info: &ShaderInfo,
) -> Result<VertexPlan, String> {
    let mut plan = VertexPlan::default();
    for input in &info.vertex_inputs {
        if input.location >= INSTANCE_FIRST_LOCATION {
            continue;
        }
        match layout
            .attributes
            .iter()
            .find(|a| a.shader_location == input.location)
        {
            Some(attr) => {
                let kind = convert::vertex_format_kind(attr.format);
                if kind != input.kind {
                    return Err(format!(
                        "mesh attribute {} at location {} is {:?} ({kind:?}) but the shader reads {:?}",
                        attr.semantic, attr.shader_location, attr.format, input.kind
                    ));
                }
                plan.mesh.push(wgpu::VertexAttribute {
                    format: convert::vertex_format(attr.format),
                    offset: u64::from(attr.offset),
                    shader_location: attr.shader_location,
                });
            }
            None => {
                let offset = match (input.kind, input.location) {
                    (InputKind::Float, 1) => DEFAULT_UNIT_Z,
                    (InputKind::Float, 3) => DEFAULT_ONE,
                    _ => DEFAULT_ZERO,
                };
                plan.defaults.push(wgpu::VertexAttribute {
                    format: convert::input_format(input.kind, input.components),
                    offset,
                    shader_location: input.location,
                });
            }
        }
    }
    Ok(plan)
}

fn compare(c: DepthCompare) -> wgpu::CompareFunction {
    match c {
        DepthCompare::Never => wgpu::CompareFunction::Never,
        DepthCompare::Less => wgpu::CompareFunction::Less,
        DepthCompare::Equal => wgpu::CompareFunction::Equal,
        DepthCompare::LessEqual => wgpu::CompareFunction::LessEqual,
        DepthCompare::Greater => wgpu::CompareFunction::Greater,
        DepthCompare::NotEqual => wgpu::CompareFunction::NotEqual,
        DepthCompare::GreaterEqual => wgpu::CompareFunction::GreaterEqual,
        DepthCompare::Always => wgpu::CompareFunction::Always,
    }
}

/// The blend state of a mode; `None` for opaque (no blending at all).
pub(crate) fn blend_state(mode: BlendMode) -> Option<wgpu::BlendState> {
    match mode {
        BlendMode::Opaque | BlendMode::Programmable => None,
        BlendMode::AlphaBlend => Some(wgpu::BlendState::ALPHA_BLENDING),
        BlendMode::Premultiplied => Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
        BlendMode::Additive => Some(wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::SrcAlpha,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
        }),
    }
}

/// Primitive state for a mesh layout and render state.
pub(crate) fn primitive_state(mesh: &MeshLayoutKey, state: &RenderState) -> wgpu::PrimitiveState {
    let triangles = mesh.topology.is_triangles();
    let strip = matches!(
        mesh.topology,
        PrimitiveTopology::TriangleStrip | PrimitiveTopology::LineStrip
    );
    wgpu::PrimitiveState {
        topology: convert::topology(mesh.topology),
        strip_index_format: if strip {
            mesh.index_format.map(convert::index_format)
        } else {
            None
        },
        front_face: match state.front_face {
            FrontFace::Ccw => wgpu::FrontFace::Ccw,
            FrontFace::Cw => wgpu::FrontFace::Cw,
        },
        cull_mode: match state.cull {
            CullMode::Back if triangles => Some(wgpu::Face::Back),
            CullMode::Front if triangles => Some(wgpu::Face::Front),
            _ => None,
        },
        ..Default::default()
    }
}

/// Depth state for a target and render state.
pub(crate) fn depth_state(
    depth: Option<wgpu::TextureFormat>,
    state: &RenderState,
) -> Option<wgpu::DepthStencilState> {
    depth.map(|format| wgpu::DepthStencilState {
        format,
        depth_write_enabled: Some(state.depth_test && state.effective_depth_write()),
        depth_compare: Some(if state.depth_test {
            compare(state.depth_compare)
        } else {
            wgpu::CompareFunction::Always
        }),
        stencil: wgpu::StencilState::default(),
        bias: wgpu::DepthBiasState::default(),
    })
}

/// Inputs of [`create_render_pipeline`].
pub(crate) struct PipelineDesc<'a> {
    pub label: &'a str,
    pub module: &'a wgpu::ShaderModule,
    /// An MSL fragment stage replacing the WGSL one.
    pub msl_fragment: Option<&'a wgpu::ShaderModule>,
    pub info: &'a ShaderInfo,
    pub layout: &'a wgpu::PipelineLayout,
    pub mesh: &'a MeshLayoutKey,
    pub plan: &'a VertexPlan,
    pub state: &'a RenderState,
    pub target: &'a TargetKey,
    /// Leave out the fragment stage and the colour target (depth prepass).
    pub depth_only: bool,
    /// The fragment entry point that adds to the order-independent
    /// transparency sums, when the pipeline draws into them instead of the
    /// main colour target.
    pub oit_entry: Option<&'a str>,
}

/// Creates a material render pipeline (callers wrap this in an error
/// scope).
pub(crate) fn create_render_pipeline(
    device: &wgpu::Device,
    desc: &PipelineDesc<'_>,
) -> wgpu::RenderPipeline {
    let mut buffers = vec![
        Some(wgpu::VertexBufferLayout {
            array_stride: u64::from(desc.mesh.layout.stride),
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &desc.plan.mesh,
        }),
        Some(wgpu::VertexBufferLayout {
            array_stride: INSTANCE_STRIDE,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &INSTANCE_ATTRIBUTES,
        }),
    ];
    if !desc.plan.defaults.is_empty() {
        buffers.push(Some(wgpu::VertexBufferLayout {
            array_stride: 0,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &desc.plan.defaults,
        }));
    }
    let accumulate = desc.oit_entry.is_some() && desc.target.oit;
    let targets = color_targets(
        desc.target,
        Some(wgpu::ColorTargetState {
            format: desc.target.color,
            blend: if accumulate {
                None
            } else {
                blend_state(desc.state.blend)
            },
            write_mask: if desc.state.color_write && !accumulate {
                wgpu::ColorWrites::ALL
            } else {
                wgpu::ColorWrites::empty()
            },
        }),
        accumulate,
    );
    device.create_material_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(desc.label),
        layout: Some(desc.layout),
        vertex: wgpu::VertexState {
            module: desc.module,
            entry_point: Some(&desc.info.vertex_entry),
            compilation_options: Default::default(),
            buffers: &buffers,
        },
        primitive: primitive_state(desc.mesh, desc.state),
        depth_stencil: depth_state(desc.target.depth, desc.state),
        multisample: wgpu::MultisampleState {
            count: desc.target.samples,
            mask: !0,
            alpha_to_coverage_enabled: false,
        },
        fragment: if desc.depth_only {
            None
        } else {
            match (desc.msl_fragment, desc.oit_entry.filter(|_| accumulate)) {
                (_, Some(entry)) => Some((desc.module, entry)),
                (Some(module), None) => Some((module, crate::shader::MSL_FRAGMENT_ENTRY)),
                (None, None) => desc
                    .info
                    .fragment_entry
                    .as_deref()
                    .map(|entry| (desc.module, entry)),
            }
            .map(|(module, entry)| wgpu::FragmentState {
                module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                targets: &targets,
            })
        },
        multiview_mask: None,
        cache: None,
    })
}

/// Layout of `@group(0)`: the frame globals uniform.
pub(crate) fn frame_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("engine frame globals"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX
                | wgpu::ShaderStages::FRAGMENT
                | wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: wgpu::BufferSize::new(FRAME_GLOBALS_SIZE),
            },
            count: None,
        }],
    })
}

/// Layout of `@group(1)`: params uniform + 4 texture/sampler pairs.
pub(crate) fn material_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    create_material_layout(device, MaterialLayout::Public)
}

pub(crate) fn create_material_layout(
    device: &wgpu::Device,
    shape: MaterialLayout,
) -> wgpu::BindGroupLayout {
    let visibility = if shape == MaterialLayout::UnlitFiltered {
        wgpu::ShaderStages::FRAGMENT
    } else {
        wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT
    };
    let mut entries = vec![wgpu::BindGroupLayoutEntry {
        binding: 0,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }];
    for slot in 0..shape.texture_slots() as u32 {
        let visibility = if slot < MATERIAL_TEXTURE_SLOTS as u32 {
            visibility
        } else {
            wgpu::ShaderStages::FRAGMENT
        };
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: 1 + 2 * slot,
            visibility,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float {
                    filterable: shape != MaterialLayout::PreviewLoad,
                },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        });
        if shape == MaterialLayout::PreviewLoad {
            break;
        }
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: 2 + 2 * slot,
            visibility,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        });
    }
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("engine material"),
        entries: &entries,
    })
}

/// Layout of `@group(2)` for `count` read-only storage buffers.
pub(crate) fn buffers_layout(device: &wgpu::Device, count: u8) -> wgpu::BindGroupLayout {
    let entries: Vec<_> = (0..u32::from(count))
        .map(|binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        })
        .collect();
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("engine storage buffers"),
        entries: &entries,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shader::{ShaderVertexInput, builtin_info};
    use engine_core::{VertexFormat, VertexSemantic};
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};

    fn hash<T: Hash>(t: &T) -> u64 {
        let mut h = DefaultHasher::new();
        t.hash(&mut h);
        h.finish()
    }

    fn key(state: RenderState, samples: u32) -> PipelineKey {
        PipelineKey {
            shader: ShaderHandle::STANDARD,
            cooked_shader: CookedShaderKey::Public,
            mesh_layout: 0,
            state,
            group2: Group2Key::None,
            target: TargetKey {
                color: wgpu::TextureFormat::Rgba8UnormSrgb,
                depth: Some(wgpu::TextureFormat::Depth32Float),
                samples,
                oit: false,
            },
            sorted_alpha: false,
            depth_only: false,
        }
    }

    #[test]
    // wgpu handles hash by id, which never changes.
    #[allow(clippy::mutable_key_type)]
    fn pipeline_keys_hash_by_every_field() {
        let a = key(RenderState::default(), 4);
        assert_eq!(a, a.clone());
        assert_eq!(hash(&a), hash(&a.clone()));
        let variants = [
            key(RenderState::default(), 1),
            key(RenderState::blended(BlendMode::Additive), 4),
            key(
                RenderState {
                    cull: CullMode::None,
                    ..RenderState::default()
                },
                4,
            ),
            PipelineKey {
                shader: ShaderHandle::UNLIT,
                ..a.clone()
            },
            PipelineKey {
                mesh_layout: 1,
                ..a.clone()
            },
            PipelineKey {
                group2: Group2Key::Buffers(2),
                ..a.clone()
            },
            PipelineKey {
                depth_only: true,
                ..a.clone()
            },
        ];
        let mut set = std::collections::HashSet::new();
        set.insert(a);
        for v in variants {
            assert!(set.insert(v), "distinct keys must not collide");
        }
    }

    #[test]
    fn standard_layout_feeds_standard_shader_without_defaults() {
        let info = builtin_info(crate::shader::Builtin::Standard).unwrap();
        let plan = plan_vertex_inputs(&VertexLayout::standard(), info).unwrap();
        let locs: Vec<u32> = plan.mesh.iter().map(|a| a.shader_location).collect();
        assert_eq!(locs, vec![0, 1, 2, 3]);
        assert!(plan.defaults.is_empty());
    }

    #[test]
    fn missing_attributes_get_constant_defaults() {
        let info = builtin_info(crate::shader::Builtin::Standard).unwrap();
        let position_only = VertexLayout::builder()
            .attribute(VertexSemantic::Position, VertexFormat::Float32x3)
            .build()
            .unwrap();
        let plan = plan_vertex_inputs(&position_only, info).unwrap();
        assert_eq!(plan.mesh.len(), 1);
        let defaults: Vec<(u32, u64, wgpu::VertexFormat)> = plan
            .defaults
            .iter()
            .map(|a| (a.shader_location, a.offset, a.format))
            .collect();
        assert_eq!(
            defaults,
            vec![
                (1, DEFAULT_UNIT_Z, wgpu::VertexFormat::Float32x3),
                (2, DEFAULT_ZERO, wgpu::VertexFormat::Float32x2),
                (3, DEFAULT_ONE, wgpu::VertexFormat::Float32x4),
            ]
        );
        // Every default attribute fits in the constant buffer.
        for a in &plan.defaults {
            assert!(a.offset + a.format.size() <= (DEFAULT_ATTRIBUTE_BYTES.len() * 4) as u64);
        }
    }

    #[test]
    fn unused_mesh_attributes_are_dropped_and_kinds_checked() {
        let info = builtin_info(crate::shader::Builtin::Unlit).unwrap();
        let plan = plan_vertex_inputs(&VertexLayout::standard(), info).unwrap();
        let locs: Vec<u32> = plan.mesh.iter().map(|a| a.shader_location).collect();
        assert_eq!(locs, vec![0, 2, 3], "unlit does not read normals");

        let layout = VertexLayout::builder()
            .attribute(VertexSemantic::Position, VertexFormat::Float32x3)
            .attribute_at(VertexSemantic::Custom(0), VertexFormat::Uint8x4, 3)
            .build()
            .unwrap();
        assert!(
            plan_vertex_inputs(&layout, info).is_err(),
            "uint fed to vec4<f32>"
        );

        let custom = ShaderInfo {
            vertex_inputs: vec![ShaderVertexInput {
                location: 5,
                kind: InputKind::Uint,
                components: 2,
            }],
            ..ShaderInfo::default()
        };
        let plan = plan_vertex_inputs(&layout, &custom).unwrap();
        assert_eq!(plan.defaults[0].format, wgpu::VertexFormat::Uint32x2);
        assert_eq!(plan.defaults[0].offset, DEFAULT_ZERO);
    }

    #[test]
    fn opaque_has_no_blend_state_and_blended_never_writes_depth() {
        assert!(blend_state(BlendMode::Opaque).is_none());
        assert!(blend_state(BlendMode::AlphaBlend).is_some());
        let mut blended = RenderState::blended(BlendMode::AlphaBlend);
        blended.depth_write = true; // ignored for blended modes
        let ds = depth_state(Some(wgpu::TextureFormat::Depth32Float), &blended).unwrap();
        assert_eq!(ds.depth_write_enabled, Some(false));
        assert_eq!(ds.depth_compare, Some(wgpu::CompareFunction::LessEqual));
        let opaque = depth_state(
            Some(wgpu::TextureFormat::Depth32Float),
            &RenderState::default(),
        )
        .unwrap();
        assert_eq!(opaque.depth_write_enabled, Some(true));
        assert!(depth_state(None, &RenderState::default()).is_none());
    }

    #[test]
    fn primitive_state_mapping() {
        let mesh = MeshLayoutKey {
            layout: VertexLayout::standard(),
            topology: PrimitiveTopology::TriangleStrip,
            index_format: Some(IndexFormat::Uint16),
        };
        let p = primitive_state(&mesh, &RenderState::default());
        assert_eq!(p.strip_index_format, Some(wgpu::IndexFormat::Uint16));
        assert_eq!(p.cull_mode, Some(wgpu::Face::Back));
        let lines = MeshLayoutKey {
            topology: PrimitiveTopology::LineList,
            ..mesh
        };
        let p = primitive_state(&lines, &RenderState::default());
        assert_eq!(p.cull_mode, None, "no culling for lines");
        assert_eq!(p.strip_index_format, None);
    }
}
