//! WGSL sources, CPU-side validation and reflection.
//!
//! Every shader is parsed and validated with [naga](https://docs.rs/naga)
//! on the CPU before it reaches a device: invalid WGSL becomes a
//! [`ShaderError`] instead of a driver panic, and this works without a GPU
//! (and on any thread). Material shaders are additionally checked against
//! the engine interface (bind groups 0–2 and vertex locations 0–15, see
//! the header of `shaders/standard.wgsl`), and their vertex inputs are
//! reflected so the renderer can supply defaults for attributes a mesh
//! lacks.

use std::sync::OnceLock;

use crate::error::ShaderError;
use crate::uniforms::{FRAME_GLOBALS_SIZE, INSTANCE_FIRST_LOCATION, TILED_LIGHTS_SIZE};

/// Source of the built-in unlit shader (`shaders/unlit.wgsl`).
pub const UNLIT_WGSL: &str = include_str!("../../../shaders/unlit.wgsl");
/// Source of the built-in Lambert-lit shader (`shaders/standard.wgsl`).
pub const STANDARD_WGSL: &str = include_str!("../../../shaders/standard.wgsl");
/// Source of the built-in metallic-roughness PBR shader (`shaders/pbr.wgsl`).
pub const PBR_WGSL: &str = include_str!("../../../shaders/pbr.wgsl");
/// WGSL prelude for custom material shaders (`shaders/prelude.wgsl`):
/// the `FrameGlobals` uniform at `@group(0) @binding(0)`, the
/// `InstanceInput` struct (locations 11–15) and the helpers
/// `instance_model`, `normal_matrix`, `safe_normalize`, `linear_to_srgb`
/// and `encode_output`. Prepend it to a custom shader's source.
pub const SHADER_PRELUDE: &str = include_str!("../../../shaders/prelude.wgsl");

/// Maximum size in bytes of a material parameter block.
pub const MAX_PARAMS_SIZE: u32 = 256;
/// Number of texture/sampler pairs in the material bind group.
pub const MATERIAL_TEXTURE_SLOTS: usize = 4;
/// Maximum number of application storage buffers per material.
pub const MATERIAL_BUFFER_SLOTS: usize = 4;
/// Maximum size in bytes of a shader's immediate data block
/// (`var<immediate>`), and of the per-node data that fills it.
///
/// wgpu tracks immediate data in 64 slots of 4 bytes, so this is the most
/// any device can use; the device must also have been created with a
/// large enough [`GpuConfig::immediate_size`](crate::GpuConfig::immediate_size).
pub const MAX_IMMEDIATE_SIZE: u32 = 256;

/// Name of the fragment function in an MSL fragment stage (see
/// `ValidatedShader::with_msl_fragment`, feature `experimental-metal`).
pub const MSL_FRAGMENT_ENTRY: &str = "fs_main";

/// Bytes of immediate data pipelines on `device` can use: its
/// `max_immediate_size` (capped at [`MAX_IMMEDIATE_SIZE`]) if it was
/// created with [`wgpu::Features::IMMEDIATES`], else 0.
pub(crate) fn device_immediate_size(device: &wgpu::Device) -> u32 {
    if device.features().contains(wgpu::Features::IMMEDIATES) {
        device.limits().max_immediate_size.min(MAX_IMMEDIATE_SIZE)
    } else {
        0
    }
}

/// Scalar type of a shader vertex input.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum InputKind {
    /// `f32` (also fed by normalised integer formats).
    Float,
    /// `u32`.
    Uint,
    /// `i32`.
    Sint,
}

/// One `@location` input of a vertex entry point.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ShaderVertexInput {
    /// The `@location(n)`.
    pub location: u32,
    /// Scalar type.
    pub kind: InputKind,
    /// Number of components (1–4).
    pub components: u32,
}

/// One `@group(2)` binding that a material shader's entry points use.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StorageBinding {
    /// The `@binding(n)`.
    pub binding: u32,
    /// The fewest bytes a buffer bound there must have, as wgpu computes
    /// it: the size of the declared type, with one element for a
    /// runtime-sized array (so a struct ending in one counts its fixed
    /// members and one element). 0 for a binding that is not a buffer.
    pub min_size: u64,
    /// Whether the binding is a `var<storage, read>` buffer, the only kind
    /// that [`Material::with_buffer`](crate::Material::with_buffer) can
    /// fill. Raw bind groups may bind anything.
    pub read_only_storage: bool,
}

/// What the engine learned about a material shader by reflection.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ShaderInfo {
    /// Shader name given at registration.
    pub name: String,
    /// Name of the vertex entry point.
    pub vertex_entry: String,
    /// Name of the fragment entry point, if any.
    pub fragment_entry: Option<String>,
    /// The vertex entry point's `@location` inputs, sorted by location.
    pub vertex_inputs: Vec<ShaderVertexInput>,
    /// Size of the material parameter block (`@group(1) @binding(0)`), if
    /// the shader declares one.
    pub params_size: Option<u32>,
    /// `true` if the shader declares any `@group(2)` binding.
    pub uses_group2: bool,
    /// The `@group(2)` bindings that the vertex or fragment entry point
    /// actually uses, sorted by binding. A binding that is declared but
    /// never used is not listed, and nothing checks what is bound there.
    pub storage_bindings: Vec<StorageBinding>,
    /// Size in bytes of the shader's immediate data block
    /// (`var<immediate>`), rounded up to a multiple of 4, if it declares
    /// one. Filled per draw from [`Node::immediates`](crate::Node::immediates).
    pub immediate_size: Option<u32>,
}

impl ShaderInfo {
    /// The declared input at `location`, if any.
    pub fn input(&self, location: u32) -> Option<&ShaderVertexInput> {
        self.vertex_inputs.iter().find(|i| i.location == location)
    }
}

fn parse_error(name: &str, source: &str, e: &naga::front::wgsl::ParseError) -> ShaderError {
    ShaderError::Parse {
        name: name.to_owned(),
        message: e.emit_to_string(source),
    }
}

/// Parses and validates WGSL, returning the naga module.
///
/// Uses naga's default capabilities (the WebGPU baseline) plus immediate
/// data (`var<immediate>`); shaders relying on other optional device
/// features are rejected here. Whether the device supports immediate data
/// is checked when a pipeline is created.
pub fn validate_wgsl(name: &str, source: &str) -> Result<naga::Module, ShaderError> {
    validate_wgsl_with_info(name, source).map(|(module, _)| module)
}

/// [`validate_wgsl`], also returning naga's analysis of the module.
pub(crate) fn validate_wgsl_with_info(
    name: &str,
    source: &str,
) -> Result<(naga::Module, naga::valid::ModuleInfo), ShaderError> {
    let module = naga::front::wgsl::parse_str(source).map_err(|e| parse_error(name, source, &e))?;
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::default() | naga::valid::Capabilities::IMMEDIATES,
    );
    let info = validator
        .validate(&module)
        .map_err(|e| ShaderError::Validation {
            name: name.to_owned(),
            message: e.emit_to_string(source),
        })?;
    Ok((module, info))
}

/// Finds the entry point of `stage`: the one named `preferred` if it
/// exists, otherwise the only one of that stage.
pub(crate) fn find_entry<'m>(
    module: &'m naga::Module,
    stage: naga::ShaderStage,
    preferred: &str,
) -> Result<Option<&'m naga::EntryPoint>, ()> {
    let mut of_stage = module.entry_points.iter().filter(|e| e.stage == stage);
    if let Some(named) = module
        .entry_points
        .iter()
        .find(|e| e.stage == stage && e.name == preferred)
    {
        return Ok(Some(named));
    }
    let first = of_stage.next();
    if of_stage.next().is_some() {
        return Err(());
    }
    Ok(first)
}

fn interface(name: &str, message: String) -> ShaderError {
    ShaderError::Interface {
        name: name.to_owned(),
        message,
    }
}

fn collect_inputs(
    module: &naga::Module,
    ty: naga::Handle<naga::Type>,
    binding: Option<&naga::Binding>,
    out: &mut Vec<(u32, naga::Handle<naga::Type>)>,
) {
    match binding {
        Some(naga::Binding::Location { location, .. }) => out.push((*location, ty)),
        Some(naga::Binding::BuiltIn(_)) => {}
        None => {
            if let naga::TypeInner::Struct { members, .. } = &module.types[ty].inner {
                for member in members {
                    collect_inputs(module, member.ty, member.binding.as_ref(), out);
                }
            }
        }
    }
}

fn input_kind(inner: &naga::TypeInner) -> Option<(InputKind, u32)> {
    let (scalar, components) = match inner {
        naga::TypeInner::Scalar(s) => (*s, 1),
        naga::TypeInner::Vector { size, scalar } => (*scalar, *size as u32),
        _ => return None,
    };
    let kind = match scalar.kind {
        naga::ScalarKind::Float => InputKind::Float,
        naga::ScalarKind::Uint => InputKind::Uint,
        naga::ScalarKind::Sint => InputKind::Sint,
        _ => return None,
    };
    Some((kind, components))
}

/// Validates a material shader and checks it against the engine interface.
pub fn reflect_material_shader(name: &str, source: &str) -> Result<ShaderInfo, ShaderError> {
    let (module, analysis) = validate_wgsl_with_info(name, source)?;
    let missing = |stage: &str| ShaderError::MissingEntryPoint {
        name: name.to_owned(),
        stage: stage.to_owned(),
    };
    let vertex = find_entry(&module, naga::ShaderStage::Vertex, "vs_main")
        .map_err(|()| missing("vertex"))?
        .ok_or_else(|| missing("vertex"))?;
    let fragment = find_entry(&module, naga::ShaderStage::Fragment, "fs_main")
        .map_err(|()| missing("fragment"))?;

    // Vertex inputs.
    let mut raw_inputs = Vec::new();
    for arg in &vertex.function.arguments {
        collect_inputs(&module, arg.ty, arg.binding.as_ref(), &mut raw_inputs);
    }
    let mut vertex_inputs = Vec::with_capacity(raw_inputs.len());
    for (location, ty) in raw_inputs {
        let (kind, components) = input_kind(&module.types[ty].inner).ok_or_else(|| {
            interface(
                name,
                format!("vertex input @location({location}) must be a scalar or vector"),
            )
        })?;
        if location > 15 {
            return Err(interface(
                name,
                format!("vertex input @location({location}) exceeds the maximum location 15"),
            ));
        }
        if location >= INSTANCE_FIRST_LOCATION && (kind != InputKind::Float || components != 4) {
            return Err(interface(
                name,
                format!("instance input @location({location}) must be vec4<f32>"),
            ));
        }
        vertex_inputs.push(ShaderVertexInput {
            location,
            kind,
            components,
        });
    }
    vertex_inputs.sort_by_key(|i| i.location);

    // What the two entry points use, by global variable.
    let entry_index = |entry: &naga::EntryPoint| {
        module
            .entry_points
            .iter()
            .position(|e| e.stage == entry.stage && e.name == entry.name)
    };
    let used_by: Vec<&naga::valid::FunctionInfo> = [Some(vertex), fragment]
        .into_iter()
        .flatten()
        .filter_map(|entry| entry_index(entry).map(|i| analysis.get_entry_point(i)))
        .collect();

    // Resource bindings.
    let gctx = module.to_ctx();
    let mut params_size = None;
    let mut uses_group2 = false;
    let mut storage_bindings = Vec::new();
    let mut immediate_size = None;
    for (handle, var) in module.global_variables.iter() {
        if var.space == naga::AddressSpace::Immediate {
            let size = module.types[var.ty].inner.size(gctx).next_multiple_of(4);
            if size > MAX_IMMEDIATE_SIZE {
                return Err(interface(
                    name,
                    format!("immediate data block is {size} bytes (max {MAX_IMMEDIATE_SIZE})"),
                ));
            }
            immediate_size = Some(immediate_size.map_or(size, |s: u32| s.max(size)));
            continue;
        }
        let Some(binding) = &var.binding else {
            continue;
        };
        let inner = &module.types[var.ty].inner;
        let (group, index) = (binding.group, binding.binding);
        let at = format!("@group({group}) @binding({index})");
        match group {
            0 => {
                if index != 0 || var.space != naga::AddressSpace::Uniform {
                    return Err(interface(
                        name,
                        format!("{at}: group 0 only has the FrameGlobals uniform at binding 0"),
                    ));
                }
                if u64::from(inner.size(gctx)) > FRAME_GLOBALS_SIZE {
                    return Err(interface(
                        name,
                        format!(
                            "{at}: frame globals block is larger than {FRAME_GLOBALS_SIZE} bytes"
                        ),
                    ));
                }
            }
            1 => match index {
                0 => {
                    if var.space != naga::AddressSpace::Uniform {
                        return Err(interface(name, format!("{at} must be var<uniform>")));
                    }
                    let size = inner.size(gctx);
                    if size > MAX_PARAMS_SIZE {
                        return Err(interface(
                            name,
                            format!(
                                "{at}: parameter block is {size} bytes (max {MAX_PARAMS_SIZE})"
                            ),
                        ));
                    }
                    params_size = Some(size);
                }
                1..=8 if index % 2 == 1 => {
                    let ok = matches!(
                        inner,
                        naga::TypeInner::Image {
                            dim: naga::ImageDimension::D2,
                            arrayed: false,
                            class: naga::ImageClass::Sampled {
                                kind: naga::ScalarKind::Float,
                                multi: false
                            },
                        }
                    );
                    if !ok {
                        return Err(interface(name, format!("{at} must be texture_2d<f32>")));
                    }
                }
                2..=8 => {
                    if !matches!(inner, naga::TypeInner::Sampler { comparison: false }) {
                        return Err(interface(name, format!("{at} must be a filtering sampler")));
                    }
                }
                _ => {
                    return Err(interface(
                        name,
                        format!("{at}: material bindings are 0..=8"),
                    ))
                }
            },
            2 => {
                uses_group2 = true;
                if used_by.iter().any(|info| !info[handle].is_empty()) {
                    storage_bindings.push(group2_binding(name, &at, index, var, inner, gctx)?);
                }
            }
            3 => {
                let ok = match index {
                    0 => matches!(
                        inner,
                        naga::TypeInner::Image {
                            dim: naga::ImageDimension::D2,
                            arrayed: true,
                            class: naga::ImageClass::Depth { multi: false },
                        }
                    ),
                    1 => matches!(inner, naga::TypeInner::Sampler { comparison: true }),
                    2 | 3 => {
                        let wanted = if index == 2 {
                            naga::ImageDimension::Cube
                        } else {
                            naga::ImageDimension::D2
                        };
                        matches!(
                            inner,
                            naga::TypeInner::Image {
                                dim,
                                arrayed: false,
                                class: naga::ImageClass::Sampled {
                                    kind: naga::ScalarKind::Float,
                                    multi: false,
                                },
                            } if *dim == wanted
                        )
                    }
                    4 => matches!(inner, naga::TypeInner::Sampler { comparison: false }),
                    5 => matches!(
                        inner,
                        naga::TypeInner::Image {
                            dim: naga::ImageDimension::D2,
                            arrayed: true,
                            class: naga::ImageClass::Depth { multi: false },
                        }
                    ),
                    6 => matches!(
                        inner,
                        naga::TypeInner::Image {
                            dim: naga::ImageDimension::D2,
                            arrayed: false,
                            class: naga::ImageClass::Sampled {
                                kind: naga::ScalarKind::Float,
                                multi: false,
                            },
                        }
                    ),
                    7 => matches!(
                        inner,
                        naga::TypeInner::Image {
                            dim: naga::ImageDimension::D2,
                            arrayed: false,
                            class: naga::ImageClass::Sampled {
                                kind: naga::ScalarKind::Uint,
                                multi: false,
                            },
                        }
                    ),
                    8 => {
                        var.space == naga::AddressSpace::Uniform
                            && u64::from(inner.size(gctx)) <= TILED_LIGHTS_SIZE
                    }
                    _ => false,
                };
                if !ok {
                    return Err(interface(
                        name,
                        format!(
                            "{at}: group 3 only has the shadow map (texture_depth_2d_array) at binding 0, \
                             its sampler_comparison at 1, the environment's specular cube \
                             (texture_cube<f32>) at 2, its BRDF table (texture_2d<f32>) at 3 \
                             and their sampler at 4, the local lights' shadow map \
                             (texture_depth_2d_array) at 5, the ambient occlusion map \
                             (texture_2d<f32>) at 6, the light tiles (texture_2d<u32>) at 7 \
                             and the tiled lights (a uniform of at most {TILED_LIGHTS_SIZE} \
                             bytes) at 8"
                        ),
                    ));
                }
            }
            _ => {
                return Err(interface(
                    name,
                    format!("{at}: only bind groups 0 to 3 are available"),
                ))
            }
        }
    }

    Ok(ShaderInfo {
        name: name.to_owned(),
        vertex_entry: vertex.name.clone(),
        fragment_entry: fragment.map(|f| f.name.clone()),
        vertex_inputs,
        params_size,
        uses_group2,
        storage_bindings: {
            storage_bindings.sort_by_key(|b: &StorageBinding| b.binding);
            storage_bindings
        },
        immediate_size,
    })
}

/// What a `@group(2)` binding at `index` (written `at`) needs from the
/// resource bound there.
fn group2_binding(
    name: &str,
    at: &str,
    index: u32,
    var: &naga::GlobalVariable,
    inner: &naga::TypeInner,
    gctx: naga::proc::GlobalCtx<'_>,
) -> Result<StorageBinding, ShaderError> {
    let buffer = matches!(
        var.space,
        naga::AddressSpace::Storage { .. } | naga::AddressSpace::Uniform
    );
    let min_size = if buffer {
        inner
            .try_size(gctx)
            .map(u64::from)
            .ok_or_else(|| interface(name, format!("{at}: the buffer type is too large")))?
    } else {
        0
    };
    let read_only_storage = matches!(
        var.space,
        naga::AddressSpace::Storage { access } if !access.contains(naga::StorageAccess::STORE)
    );
    Ok(StorageBinding {
        binding: index,
        min_size,
        read_only_storage,
    })
}

/// A material shader whose source passed [`reflect_material_shader`], kept
/// with its reflection.
///
/// Validation is the expensive part of registering a shader. A host that
/// edits its scene on another thread can validate on the calling thread,
/// report errors there, and move the result to the scene with
/// [`Scene::add_validated_shader`](crate::Scene::add_validated_shader),
/// which does not validate again. The only way to make one is
/// [`ValidatedShader::new`].
#[derive(Clone, Debug)]
pub struct ValidatedShader {
    source: std::sync::Arc<str>,
    info: ShaderInfo,
    msl_fragment: Option<std::sync::Arc<str>>,
}

impl ValidatedShader {
    /// Validates `source` as a material shader named `name`.
    pub fn new(name: &str, source: &str) -> Result<Self, ShaderError> {
        let info = reflect_material_shader(name, source)?;
        Ok(Self {
            source: std::sync::Arc::from(source),
            info,
            msl_fragment: None,
        })
    }

    /// **Experimental.** A material shader whose vertex stage and interface
    /// come from WGSL and whose fragment stage is Metal Shading Language,
    /// passed to Metal as is (wgpu's passthrough shaders).
    ///
    /// The point is what WGSL cannot express: an MSL fragment function may
    /// read the colour attachment it is about to overwrite
    /// (`float4 dst [[color(0)]]`), which gives programmable blending on
    /// Apple GPUs; pair it with
    /// [`BlendMode::Programmable`](crate::BlendMode::Programmable).
    ///
    /// `wgsl` is validated and reflected as by [`ValidatedShader::new`]; it
    /// needs a vertex entry point, and any fragment entry point in it is
    /// ignored. `msl` must define `fragment ... fs_main(...)`
    /// ([`MSL_FRAGMENT_ENTRY`]) whose `[[stage_in]]` members are named
    /// `[[user(locN)]]` after the WGSL vertex outputs at `@location(N)`.
    /// Resources follow wgpu's Metal slot assignment (see the
    /// custom-rendering guide). The device needs
    /// [`GpuConfig::passthrough_shaders`](crate::GpuConfig::passthrough_shaders)
    /// and the Metal backend; otherwise the shader is reported once and its
    /// materials are skipped. MSL compile errors are reported without
    /// Metal's diagnostic text.
    ///
    /// # Safety
    ///
    /// Nothing checks the MSL; it runs as native GPU code.
    ///
    /// - **Compile failure is not a safety violation.** MSL that Metal does
    ///   not compile is reported ([`ShaderError::Device`]) and the shader's
    ///   materials are skipped.
    /// - **The caller guarantees** that `fs_main` matches the WGSL vertex
    ///   outputs and the engine's resource slots, that every resource access
    ///   stays within what is bound, and that the source is trusted (as
    ///   trusted as native GPU code the application runs itself).
    ///
    /// Breaking those guarantees can produce garbage, GPU errors, device
    /// loss, or reads and writes of memory outside the bound resources.
    ///
    /// Requires the `experimental-metal` feature; outside the semver
    /// guarantees.
    #[cfg(feature = "experimental-metal")]
    #[allow(unsafe_code)]
    pub unsafe fn with_msl_fragment(
        name: &str,
        wgsl: &str,
        msl: &str,
    ) -> Result<Self, ShaderError> {
        let info = reflect_material_shader(name, wgsl)?;
        if !msl.contains(MSL_FRAGMENT_ENTRY) {
            return Err(interface(
                name,
                format!("the MSL fragment stage has no `{MSL_FRAGMENT_ENTRY}` function"),
            ));
        }
        Ok(Self {
            source: std::sync::Arc::from(wgsl),
            info,
            msl_fragment: Some(std::sync::Arc::from(msl)),
        })
    }

    /// The MSL fragment stage, if the shader has one.
    pub fn msl_fragment(&self) -> Option<&str> {
        self.msl_fragment.as_deref()
    }

    /// What reflection found.
    pub fn info(&self) -> &ShaderInfo {
        &self.info
    }

    /// The WGSL source.
    pub fn source(&self) -> &str {
        &self.source
    }

    pub(crate) fn into_parts(
        self,
    ) -> (std::sync::Arc<str>, ShaderInfo, Option<std::sync::Arc<str>>) {
        (self.source, self.info, self.msl_fragment)
    }
}

/// The built-in material shaders, in the order of their scene slots.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Builtin {
    Unlit,
    Standard,
    Pbr,
}

impl Builtin {
    /// Every built-in shader, in slot order.
    pub(crate) const ALL: [Builtin; 3] = [Builtin::Unlit, Builtin::Standard, Builtin::Pbr];

    pub(crate) fn name(self) -> &'static str {
        match self {
            Builtin::Unlit => "unlit",
            Builtin::Standard => "standard",
            Builtin::Pbr => "pbr",
        }
    }

    pub(crate) fn source(self) -> &'static str {
        match self {
            Builtin::Unlit => UNLIT_WGSL,
            Builtin::Standard => STANDARD_WGSL,
            Builtin::Pbr => PBR_WGSL,
        }
    }
}

/// Reflection of the built-in shaders, computed once per process.
pub(crate) fn builtin_info(builtin: Builtin) -> Result<&'static ShaderInfo, &'static ShaderError> {
    static CELLS: [OnceLock<Result<ShaderInfo, ShaderError>>; 3] =
        [OnceLock::new(), OnceLock::new(), OnceLock::new()];
    CELLS[builtin as usize]
        .get_or_init(|| reflect_material_shader(builtin.name(), builtin.source()))
        .as_ref()
}

/// Removes `//` line comments and (nested) `/* */` block comments.
pub(crate) fn strip_comments(source: &str) -> String {
    let bytes = source.as_bytes();
    let mut out = String::with_capacity(source.len());
    let mut i = 0;
    let mut depth = 0usize;
    let mut start = 0;
    while i < bytes.len() {
        if depth == 0 && bytes[i..].starts_with(b"//") {
            out.push_str(&source[start..i]);
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            start = i;
        } else if bytes[i..].starts_with(b"/*") {
            if depth == 0 {
                out.push_str(&source[start..i]);
            }
            depth += 1;
            i += 2;
        } else if depth > 0 && bytes[i..].starts_with(b"*/") {
            depth -= 1;
            i += 2;
            if depth == 0 {
                start = i;
            }
        } else {
            i += 1;
        }
    }
    if depth == 0 && start < source.len() {
        out.push_str(&source[start..]);
    }
    out
}

/// Returns `true` if the WGSL source declares a `var<private>` (ignoring
/// comments and whitespace). Module-scope private variables are copied per
/// invocation by some backends and are a measured performance hazard on
/// Metal; lookup tables belong in `const` declarations instead.
pub fn contains_private_var(source: &str) -> bool {
    let code: String = strip_comments(source)
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect();
    code.contains("var<private>") || code.contains("var<private,")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::uniforms::{FrameGlobals, InstanceRecord, StandardParams};
    use std::mem::{offset_of, size_of};

    const SHIPPED: [(&str, &str); 4] = [
        ("unlit", UNLIT_WGSL),
        ("standard", STANDARD_WGSL),
        ("pbr", PBR_WGSL),
        ("prelude", SHADER_PRELUDE),
    ];

    #[test]
    fn every_shipped_shader_validates() {
        for (name, src) in SHIPPED {
            validate_wgsl(name, src).unwrap_or_else(|e| panic!("{e}"));
        }
        let unlit = builtin_info(Builtin::Unlit).unwrap();
        let standard = builtin_info(Builtin::Standard).unwrap();
        assert_eq!(unlit.vertex_entry, "vs_main");
        assert_eq!(standard.fragment_entry.as_deref(), Some("fs_main"));
        assert_eq!(standard.params_size, Some(32));
        let locs: Vec<u32> = standard.vertex_inputs.iter().map(|i| i.location).collect();
        assert_eq!(locs, vec![0, 1, 2, 3, 11, 12, 13, 14, 15]);
        let locs: Vec<u32> = unlit.vertex_inputs.iter().map(|i| i.location).collect();
        assert_eq!(locs, vec![0, 2, 3, 11, 12, 13, 14, 15]);
        assert!(!standard.uses_group2);
        let pbr = builtin_info(Builtin::Pbr).unwrap();
        assert_eq!(pbr.params_size, Some(64));
        let locs: Vec<u32> = pbr.vertex_inputs.iter().map(|i| i.location).collect();
        assert_eq!(locs, vec![0, 1, 2, 3, 4, 11, 12, 13, 14, 15]);
        assert!(!pbr.uses_group2);
        // Only the built-in shaders have the OIT fragment entries (`fs_oit*`), which the
        // storage-binding reflection does not look at: none of them may declare group 2.
        assert!(!unlit.uses_group2);
    }

    #[test]
    fn no_shipped_shader_uses_private_vars() {
        for (name, src) in SHIPPED {
            assert!(!contains_private_var(src), "{name} declares var<private>");
        }
    }

    #[test]
    fn private_var_lint_detects_and_ignores_comments() {
        assert!(contains_private_var("var<private> x: f32;"));
        assert!(contains_private_var(
            "var < private > table: array<f32, 4>;"
        ));
        assert!(!contains_private_var(
            "// var<private> in a comment\nconst T = 1.0;"
        ));
        assert!(!contains_private_var(
            "/* var<private> /* nested */ */ const T = 1.0;"
        ));
        assert!(!contains_private_var("var<uniform> u: f32;"));
    }

    /// The argument lists of every `select(...)` call in `src`.
    fn select_arguments(src: &str) -> Vec<&str> {
        let mut out = Vec::new();
        for (start, _) in src.match_indices("select(") {
            let args = start + "select(".len();
            let mut depth = 1usize;
            let end = src[args..]
                .char_indices()
                .find_map(|(i, c)| {
                    match c {
                        '(' => depth += 1,
                        ')' => depth -= 1,
                        _ => {}
                    }
                    (depth == 0).then_some(args + i)
                })
                .expect("balanced select(");
            out.push(&src[args..end]);
        }
        out
    }

    /// `select` evaluates both arms, so a division in one runs even where
    /// the condition discards it (M7): the guarded helpers clamp instead.
    #[test]
    fn no_shipped_select_divides() {
        for (name, src) in SHIPPED {
            let code = strip_comments(src);
            let calls = select_arguments(&code);
            assert!(!calls.is_empty(), "{name}");
            for args in calls {
                assert!(!args.contains('/'), "{name}: select({args})");
            }
        }
        assert_eq!(
            select_arguments("select(a, f(b) / c, d) + select(x, y, z)"),
            ["a, f(b) / c, d", "x, y, z"]
        );
    }

    fn interface_section(src: &str) -> &str {
        let begin = src
            .find("// ---- begin engine interface")
            .expect("begin marker");
        let end = src
            .find("// ---- end engine interface ----")
            .expect("end marker");
        &src[begin..end]
    }

    #[test]
    fn builtin_shaders_share_the_prelude_interface_verbatim() {
        let prelude = interface_section(SHADER_PRELUDE);
        assert_eq!(interface_section(UNLIT_WGSL), prelude);
        assert_eq!(interface_section(STANDARD_WGSL), prelude);
        assert_eq!(interface_section(PBR_WGSL), prelude);
    }

    /// Returns `(span, [(member name, offset)])` of the named WGSL struct.
    fn wgsl_struct(module: &naga::Module, name: &str) -> (u32, Vec<(String, u32)>) {
        for (_, ty) in module.types.iter() {
            if ty.name.as_deref() == Some(name) {
                if let naga::TypeInner::Struct { members, span } = &ty.inner {
                    let m = members
                        .iter()
                        .map(|m| (m.name.clone().unwrap_or_default(), m.offset))
                        .collect();
                    return (*span, m);
                }
            }
        }
        panic!("struct {name} not found");
    }

    #[test]
    fn wgsl_structs_mirror_rust_structs() {
        let frame_rust = [
            ("view_proj", offset_of!(FrameGlobals, view_proj)),
            ("view", offset_of!(FrameGlobals, view)),
            ("inv_view_proj", offset_of!(FrameGlobals, inv_view_proj)),
            ("camera_position", offset_of!(FrameGlobals, camera_position)),
            ("viewport", offset_of!(FrameGlobals, viewport)),
            ("ambient", offset_of!(FrameGlobals, ambient)),
            ("light_direction", offset_of!(FrameGlobals, light_direction)),
            ("light_color", offset_of!(FrameGlobals, light_color)),
            ("params", offset_of!(FrameGlobals, params)),
            (
                "local_light_count",
                offset_of!(FrameGlobals, local_light_count),
            ),
            ("local_lights", offset_of!(FrameGlobals, local_lights)),
            (
                "shadow_view_proj",
                offset_of!(FrameGlobals, shadow_view_proj),
            ),
            ("shadow_splits", offset_of!(FrameGlobals, shadow_splits)),
            ("shadow_params", offset_of!(FrameGlobals, shadow_params)),
            (
                "shadow_normal_bias",
                offset_of!(FrameGlobals, shadow_normal_bias),
            ),
            (
                "shadow_depth_bias",
                offset_of!(FrameGlobals, shadow_depth_bias),
            ),
            ("environment", offset_of!(FrameGlobals, environment)),
            ("environment_sh", offset_of!(FrameGlobals, environment_sh)),
            ("local_shadow", offset_of!(FrameGlobals, local_shadow)),
            (
                "local_shadow_view_proj",
                offset_of!(FrameGlobals, local_shadow_view_proj),
            ),
            (
                "local_shadow_params",
                offset_of!(FrameGlobals, local_shadow_params),
            ),
            ("light_grid", offset_of!(FrameGlobals, light_grid)),
        ];
        for (name, src) in SHIPPED {
            let module = validate_wgsl(name, src).unwrap();
            let (span, members) = wgsl_struct(&module, "FrameGlobals");
            assert_eq!(
                span as usize,
                size_of::<FrameGlobals>(),
                "{name}: FrameGlobals size"
            );
            let expected: Vec<(String, u32)> = frame_rust
                .iter()
                .map(|(n, o)| (n.to_string(), *o as u32))
                .collect();
            assert_eq!(members, expected, "{name}: FrameGlobals layout");
        }
        for (name, src) in [("unlit", UNLIT_WGSL), ("standard", STANDARD_WGSL)] {
            let module = validate_wgsl(name, src).unwrap();
            let (span, members) = wgsl_struct(&module, "StandardParams");
            assert_eq!(span as usize, size_of::<StandardParams>());
            assert_eq!(
                members,
                vec![
                    (
                        "base_color".to_string(),
                        offset_of!(StandardParams, base_color) as u32
                    ),
                    (
                        "alpha_cutoff".to_string(),
                        offset_of!(StandardParams, alpha_cutoff) as u32
                    ),
                ]
            );
        }
    }

    #[test]
    fn pbr_params_mirror_the_wgsl_block() {
        use crate::uniforms::PbrParams;
        let module = validate_wgsl("pbr", PBR_WGSL).unwrap();
        let (span, members) = wgsl_struct(&module, "PbrParams");
        assert_eq!(span as usize, size_of::<PbrParams>());
        let expected = [
            ("base_color", offset_of!(PbrParams, base_color)),
            ("emissive", offset_of!(PbrParams, emissive)),
            ("metallic", offset_of!(PbrParams, metallic)),
            ("roughness", offset_of!(PbrParams, roughness)),
            ("normal_scale", offset_of!(PbrParams, normal_scale)),
            (
                "occlusion_strength",
                offset_of!(PbrParams, occlusion_strength),
            ),
            ("alpha_cutoff", offset_of!(PbrParams, alpha_cutoff)),
            ("flags", offset_of!(PbrParams, flags)),
        ];
        for (name, offset) in expected {
            assert!(
                members.contains(&(name.to_string(), offset as u32)),
                "{name} at {offset}: {members:?}"
            );
        }
    }

    #[test]
    fn instance_input_mirrors_instance_record() {
        let info = builtin_info(Builtin::Standard).unwrap();
        let instance: Vec<_> = info
            .vertex_inputs
            .iter()
            .filter(|i| i.location >= INSTANCE_FIRST_LOCATION)
            .collect();
        assert_eq!(instance.len(), 5);
        // 5 vec4<f32> = the 80-byte record.
        let bytes: u32 = instance.iter().map(|i| i.components * 4).sum();
        assert_eq!(bytes as usize, size_of::<InstanceRecord>());
    }

    #[test]
    fn invalid_wgsl_is_an_error() {
        let err = reflect_material_shader("bad", "fn oops( {").unwrap_err();
        assert!(matches!(err, ShaderError::Parse { .. }), "{err}");
        let err = reflect_material_shader(
            "types",
            "@vertex fn vs_main() -> @builtin(position) vec4<f32> { return 1.0; }",
        )
        .unwrap_err();
        assert!(
            matches!(
                err,
                ShaderError::Parse { .. } | ShaderError::Validation { .. }
            ),
            "{err}"
        );
        let err = reflect_material_shader(
            "noentry",
            "@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }",
        )
        .unwrap_err();
        assert!(
            matches!(err, ShaderError::MissingEntryPoint { .. }),
            "{err}"
        );
    }

    #[test]
    fn interface_violations_are_reported() {
        let big_params = format!(
            "{SHADER_PRELUDE}
            struct P {{ data: array<vec4<f32>, 17> }};
            @group(1) @binding(0) var<uniform> p: P;
            @vertex fn vs_main(@location(0) pos: vec3<f32>) -> @builtin(position) vec4<f32> {{
                return vec4<f32>(pos, 1.0) + p.data[0];
            }}"
        );
        let err = reflect_material_shader("big", &big_params).unwrap_err();
        assert!(matches!(err, ShaderError::Interface { .. }), "{err}");

        let group3 = "@group(3) @binding(0) var<uniform> u: vec4<f32>;
            @vertex fn vs_main() -> @builtin(position) vec4<f32> { return u; }";
        assert!(matches!(
            reflect_material_shader("g3", group3),
            Err(ShaderError::Interface { .. })
        ));

        let bad_instance = "@vertex fn vs_main(@location(12) m: vec3<f32>) -> @builtin(position) vec4<f32> { return vec4<f32>(m, 1.0); }";
        assert!(matches!(
            reflect_material_shader("inst", bad_instance),
            Err(ShaderError::Interface { .. })
        ));

        let custom = format!(
            "{SHADER_PRELUDE}
            @group(2) @binding(0) var<storage, read> data: array<vec4<f32>>;
            @vertex fn main_v(@location(0) pos: vec3<f32>, @location(7) w: u32, inst: InstanceInput)
                -> @builtin(position) vec4<f32> {{
                return frame.view_proj * instance_model(inst) * vec4<f32>(pos, 1.0) + data[w];
            }}
            @fragment fn main_f() -> @location(0) vec4<f32> {{ return encode_output(vec4<f32>(1.0)); }}"
        );
        let info = reflect_material_shader("custom", &custom).unwrap();
        assert_eq!(info.vertex_entry, "main_v");
        assert_eq!(info.fragment_entry.as_deref(), Some("main_f"));
        assert!(info.uses_group2);
        assert_eq!(
            info.input(7),
            Some(&ShaderVertexInput {
                location: 7,
                kind: InputKind::Uint,
                components: 1
            })
        );
    }

    #[test]
    fn strip_comments_keeps_code() {
        assert_eq!(strip_comments("a // b\nc"), "a \nc");
        assert_eq!(strip_comments("a /* b */ c"), "a  c");
    }

    fn immediate_shader(block: &str) -> String {
        format!(
            "{SHADER_PRELUDE}
            {block}
            @vertex fn vs_main(@location(0) pos: vec3<f32>) -> @builtin(position) vec4<f32> {{
                return frame.view_proj * vec4<f32>(pos, 1.0);
            }}
            @fragment fn fs_main() -> @location(0) vec4<f32> {{
                return vec4<f32>(imm.x);
            }}"
        )
    }

    #[test]
    fn group2_storage_sizes_are_reflected() {
        let source = "
            struct Tail { scale: vec4<f32>, items: array<vec2<f32>> }
            @group(2) @binding(0) var<storage, read> tint: array<vec4<f32>, 4>;
            @group(2) @binding(1) var<storage, read> open: array<vec4<f32>>;
            @group(2) @binding(2) var<storage, read> unused: array<vec4<f32>, 64>;
            @group(2) @binding(3) var<storage, read> tail: Tail;
            @group(2) @binding(4) var<uniform> block: vec4<f32>;
            @vertex fn vs_main(@location(0) p: vec3<f32>) -> @builtin(position) vec4<f32> {
                return vec4<f32>(p, 1.0) * open[1].x;
            }
            @fragment fn fs_main() -> @location(0) vec4<f32> {
                return tint[0] + tail.scale * tail.items[2].x + block;
            }";
        let info = reflect_material_shader("storage", source).unwrap();
        assert!(info.uses_group2);
        let shape: Vec<(u32, u64, bool)> = info
            .storage_bindings
            .iter()
            .map(|b| (b.binding, b.min_size, b.read_only_storage))
            .collect();
        // A fixed array: its size; a runtime array: one element; a struct
        // ending in one: its fixed part and one element; the unused binding
        // is not listed; a uniform is a buffer but not read-only storage.
        assert_eq!(
            shape,
            [(0, 64, true), (1, 16, true), (3, 32, true), (4, 16, false)]
        );
        let none = reflect_material_shader(
            "plain",
            "@vertex fn vs_main(@location(0) p: vec3<f32>) -> @builtin(position) vec4<f32> {
                return vec4<f32>(p, 1.0);
            }",
        )
        .unwrap();
        assert!(none.storage_bindings.is_empty() && !none.uses_group2);
        let writable = reflect_material_shader(
            "writable",
            "@group(2) @binding(0) var<storage, read_write> data: array<u32, 2>;
            @vertex fn vs_main(@location(0) p: vec3<f32>) -> @builtin(position) vec4<f32> {
                return vec4<f32>(p, f32(data[0]));
            }",
        )
        .unwrap();
        assert_eq!(
            writable.storage_bindings,
            [StorageBinding {
                binding: 0,
                min_size: 8,
                read_only_storage: false
            }]
        );
    }

    #[test]
    fn immediate_blocks_are_reflected() {
        let info = reflect_material_shader("none", UNLIT_WGSL).unwrap();
        assert_eq!(info.immediate_size, None);

        let src = immediate_shader("var<immediate> imm: vec4<f32>;");
        assert_eq!(
            reflect_material_shader("v4", &src).unwrap().immediate_size,
            Some(16)
        );

        // A vec3 is 12 bytes; a struct rounds up to its alignment.
        let src = immediate_shader("var<immediate> imm: vec3<f32>;");
        assert_eq!(
            reflect_material_shader("v3", &src).unwrap().immediate_size,
            Some(12)
        );
        let src = immediate_shader("struct I { x: f32, c: vec3<f32> }; var<immediate> imm: I;");
        assert_eq!(
            reflect_material_shader("s", &src).unwrap().immediate_size,
            Some(32)
        );

        let src = immediate_shader(
            "struct I { x: f32, a: mat4x4<f32>, b: mat4x4<f32>, c: mat4x4<f32>, d: mat4x4<f32> };
            var<immediate> imm: I;",
        );
        let err = reflect_material_shader("big", &src).unwrap_err();
        assert!(matches!(err, ShaderError::Interface { .. }), "{err}");
        assert!(err.to_string().contains("immediate"), "{err}");
    }
}
