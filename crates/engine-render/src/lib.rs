//! # engine-render
//!
//! A lightweight, rendering-only [wgpu](https://wgpu.rs) renderer built on
//! [`engine_core`].
//!
//! ## Architecture
//!
//! * [`Scene`] — a CPU-only, `Send`, device-free description of what to
//!   draw: meshes, textures, shaders, storage buffers, materials, nodes,
//!   camera and lights, addressed by generational handles. It can be built
//!   and edited on any thread, before a device exists.
//! * [`Renderer`] — realises a scene on a device and encodes frames.
//!   [`Renderer::encode`] records commands and *stages* every buffer and
//!   texture write in an [`UploadQueue`]; it never touches a
//!   `wgpu::Queue`. The host flushes the upload queue and submits, which
//!   lets it gate all queue access (e.g. while an app is backgrounded).
//! * [`Engine`] — the batteries-included owner of a [`GpuContext`],
//!   renderer, scene, upload queue and [`FrameScheduler`], presenting to a
//!   [`RenderSurface`] or rendering headless. In
//!   [`RenderMode::OnDemand`] an unchanged scene submits no GPU work.
//! * Extension points — [`FrameHooks`] run inside the frame's encoder
//!   before and after the main pass; [`FullscreenPass`] and
//!   [`ComputeTask`] are the building blocks for post-processing and
//!   compute. Hooks are *restricted* by default: they work through the
//!   opaque handles of [`ext`] and are never given a wgpu object, so safe
//!   hook code cannot reach the device or its queue; raw wgpu is the
//!   `unsafe` opt-in [`FrameContext::trusted`]. Custom WGSL material
//!   shaders follow the interface documented in [`shader`] and in the
//!   header of the built-in shaders.
//!
//! ## Example
//!
//! ```no_run
//! use engine_render::prelude::*;
//!
//! # fn main() -> Result<(), RenderError> {
//! let mut engine = Engine::new_headless(&GpuConfig::default(), EngineConfig::default())?;
//! let scene = engine.scene_mut();
//! let mesh = scene.add_mesh(primitives::cube(1.0))?;
//! let material = scene.add_material(Material::lit(Color::rgb(0.8, 0.3, 0.2)))?;
//! scene.add_node(Node::new(mesh, material));
//! scene.set_camera(Camera::default().looking_at(Vec3::new(2.0, 2.0, 3.0), Vec3::ZERO, Vec3::Y));
//! let image = engine.render_to_image(256, 256)?;
//! assert_eq!(image.width, 256);
//! # Ok(())
//! # }
//! ```
//!
//! ## Conventions
//!
//! Those of [`engine_core`]: right-handed, +Y up, column-vector matrices,
//! clip-space depth 0..1, counter-clockwise front faces, linear colours.
//! The built-in shaders output correct sRGB on both sRGB and non-sRGB
//! targets.
//!
//! ## Experimental features
//!
//! * `experimental-metal` (off by default) — shaders whose fragment stage
//!   is Metal Shading Language, passed to Metal unchecked
//!   (`ValidatedShader::with_msl_fragment`,
//!   `Scene::add_shader_with_msl_fragment`), for programmable blending on
//!   Apple GPUs, and order-independent transparency on Apple GPUs
//!   (`RenderSettings::order_independent_transparency`, which needs the
//!   feature to take effect). Experimental APIs are outside the semver guarantees: they
//!   may change or go away in any release. Without the feature the rest of
//!   the API is unchanged ([`BlendMode::Programmable`],
//!   [`GpuConfig::passthrough_shaders`] and frame stages stay available).

#![deny(unsafe_code)]
#![warn(missing_docs)]

pub use engine_core;
pub use wgpu;

pub mod baked;
mod context;
mod convert;
mod draw_list;
mod engine;
mod error;
pub mod ext;
mod handle;
mod hooks;
mod material;
mod offscreen;
mod pipeline;
mod postfx;
mod renderer;
mod scene;
mod scope;
pub mod shader;
mod source_fingerprint;
pub mod streaming;
mod surface;
mod target;
mod texture;
mod timing;
mod uniforms;
mod upload;
pub mod visibility;

pub use renderer::{RefractionStatus, SurfaceEffectsReport, SurfaceFallback, SurfaceStatus};
pub use scene::surface_effects::{
    GlassRefraction, HeightFog, SpecularAa, SurfaceEffectError, SurfaceEffects, ThinGlass,
};

pub use context::{
    GpuCapabilities, GpuConfig, GpuContext, GpuErrors, LimitsPolicy, require_immediates,
    require_passthrough_shaders,
};
pub use convert::{index_format, topology, vertex_attributes, vertex_format};
pub use engine::{Engine, EngineConfig, FrameOutcome, SkipReason};
pub use engine_core::{FramePacing, FrameScheduler, RenderMode};
pub use error::{GpuError, RenderError, SceneError, ShaderError};
pub use handle::{
    BufferHandle, LightHandle, MaterialHandle, MeshHandle, NodeHandle, Scoped, ShaderHandle,
    TextureHandle,
};
pub use hooks::{FrameContext, FrameHooks, FrameStage, FrameStages, NoHooks, TrustedFrame};
pub use material::{
    BlendMode, CullMode, DepthCompare, FrontFace, Material, PbrMaterial, RawBindGroup, RenderState,
};
pub use offscreen::{OffscreenTarget, PixelReadback, padded_bytes_per_row};
pub use pipeline::TargetKey;
pub use postfx::restricted::{ComputeTask, FullscreenPass, FullscreenPassDesc};
pub use postfx::{FULLSCREEN_OUTPUT_WGSL, FULLSCREEN_VERTEX_WGSL};
pub use renderer::mobile::{
    LightingSettings, ProfileError, ProfileFrameStage, ProfilePostSettings, RenderDiagnostics,
    RenderPolicy, RenderProfileFrame, RendererCapabilities, RendererProfile, ShadowDrawReport,
    ShadowDrawState, StreamingSettings,
};
pub use renderer::{
    AttachmentLoad, AttachmentOperations, BloomWork, BudgetLimit, BudgetViolation, CityCellError,
    CityCellGrid, CityCellSide, CityCellVisibility, CityCellWall, ColorGradeError,
    ColorGradeReport, ColorGradeStatus, EffectiveFeatures, EncodedFrame, EncodedFrames,
    FeatureStatus, ForwardLightingFallback, ForwardLightingMode, ForwardLightingReport,
    FrameAttachment, FrameDiagnostics, FramePass, FrameResource, FrameResourceLifetime,
    FrameResources, FrameWork, HDR_FORMAT, InventoryGap, MAX_BLOOM_LEVELS,
    MaterialUniformInventory, PipelineInventory, PostProcessQuality, PostProcessReport,
    RecordedPass, RenderFeatures, RenderSettings, RenderStats, Renderer, RendererRetirement,
    ResourceBudget, ResourceCounts, ResourceInventory, ResourcePressure, ResourceRelief,
    SampledMemoryPeak, ShadowReuseLayers, ShadowReuseReport, ShadowReuseStatus, SsaoResolution,
    SsaoWork, StreamFrameReceipt, TONE_MAPPING_WGSL, TextureAllocation, TextureOwner, ToneMapping,
    UploadInventory, needs_manual_srgb,
};
pub use renderer::{
    PipelineCapture, PipelineCreationCounts, PipelineDescriptor, PipelineManifest,
    PipelinePriority, PipelineWarmup, PipelineWarmupCounts, PipelineWarmupReport,
};
pub use scene::{
    AmbientOcclusion, Bloom, DEFAULT_LOD_HYSTERESIS, DecalProjector, Environment,
    EnvironmentSource, ImmediateData, InstanceTransform, Lod, LodLevel, MeshDecalError,
    MeshDecalHandle, MeshDecalStatus, MeshInfo, MeshUsage, Node, ResourceRetention, Scene,
    ShadowSettings, TextureInfo,
};
pub use surface::{
    AcquireAction, AcquireOutcome, AcquireStatus, MAX_CONSECUTIVE_LOST, RenderSurface,
    SurfaceConfig, SurfaceFrame, acquire_action,
};
pub use target::{
    AttachmentAction, AttachmentIdleStatus, AttachmentPoolReport, FrameTarget,
    normalize_sample_count,
};
pub use texture::{
    AddressMode, FilterMode, SamplerDesc, TextureOptions, mip_level_count, texture_format,
};
pub use uniforms::{
    FRAME_GLOBALS_SIZE, FrameGlobals, INSTANCE_STRIDE, InstanceRecord, LocalLightRecord,
    MAX_LOCAL_LIGHTS, MAX_LOCAL_SHADOW_LAYERS, MAX_SHADOW_CASCADES, MAX_TILED_LIGHTS,
    PBR_FLAG_NORMAL_MAP, PbrParams, StandardParams,
};
pub use upload::{TextureRegion, UploadQueue, UploadStats};

/// The types most applications need, plus [`engine_core::prelude`].
pub mod prelude {
    pub use crate::{
        BlendMode, BufferHandle, CullMode, Engine, EngineConfig, FrameContext, FrameHooks,
        FrameOutcome, FrameTarget, GpuConfig, GpuContext, ImmediateData, InstanceTransform,
        LightHandle, Lod, LodLevel, Material, MaterialHandle, MeshHandle, MeshUsage, Node,
        NodeHandle, OffscreenTarget, PbrMaterial, PixelReadback, RenderError, RenderSettings,
        RenderStats, Renderer, Scene, ShaderHandle, SkipReason, TextureHandle, TextureOptions,
        ToneMapping, UploadQueue,
    };
    pub use engine_core::prelude::*;
}

#[cfg(test)]
mod source_rules {
    //! Repository rules checked against the source text.

    mod scan;

    use std::path::Path;

    use scan::library_code;

    /// Calls that touch the queue or block on the GPU.
    const QUEUE_CALLS: &[&str] = &[
        "write_buffer(",
        "write_texture(",
        ".submit(",
        ".present(",
        "map_async",
        "on_submitted_work_done",
        "StagingBelt",
        "mapped_at_creation: true",
        ".poll(",
    ];

    /// Files allowed to contain them.
    const ALLOWED: &[&str] = &[
        "upload.rs",
        "engine.rs",
        "offscreen.rs",
        "context.rs",
        "timing.rs",
    ];

    /// Every `.rs` file under `src`, recursively, named by its path relative
    /// to `src` with `/` separators (`scene.rs`, `renderer/mod.rs`, …).
    fn sources() -> Vec<(String, String)> {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut out = Vec::new();
        let mut folders = vec![dir.clone()];
        while let Some(folder) = folders.pop() {
            let entries = std::fs::read_dir(&folder).expect("src directory");
            for entry in entries {
                let path = entry.expect("dir entry").path();
                if path.is_dir() {
                    folders.push(path);
                } else if path.extension().is_some_and(|e| e == "rs") {
                    let name = path
                        .strip_prefix(&dir)
                        .expect("inside src")
                        .components()
                        .map(|c| c.as_os_str().to_string_lossy())
                        .collect::<Vec<_>>()
                        .join("/");
                    let text = std::fs::read_to_string(&path).expect("source file");
                    out.push((name, text));
                }
            }
        }
        assert!(out.len() > 10, "found the sources");
        out
    }

    /// The top-level module a path belongs to, by file or directory name.
    fn top_level_module(name: &str) -> &str {
        match name.split_once('/') {
            Some((module, _)) => module,
            None => name.trim_end_matches(".rs"),
        }
    }

    const PANICKING_CALLS: &[&str] = &[
        ".unwrap()",
        ".expect(",
        "panic!(",
        "unreachable!(",
        "todo!(",
    ];

    fn forbidden_calls<'a>(code: &str, patterns: &'a [&str]) -> Vec<(usize, &'a str)> {
        code.lines()
            .enumerate()
            .flat_map(|(index, line)| {
                patterns
                    .iter()
                    .copied()
                    .filter(move |pattern| line.contains(pattern))
                    .map(move |pattern| (index + 1, pattern))
            })
            .collect()
    }

    #[test]
    fn queue_calls_only_in_allowed_files() {
        for (name, text) in sources() {
            if ALLOWED.contains(&name.as_str()) {
                continue;
            }
            let code = library_code(&text, false);
            let calls = forbidden_calls(&code, QUEUE_CALLS);
            assert!(
                calls.is_empty(),
                "{name} contains {calls:?}; queue access belongs in {ALLOWED:?}"
            );
        }
    }

    #[test]
    fn renderer_never_names_the_queue() {
        for (name, text) in sources() {
            if ["renderer", "hooks", "ext", "pipeline", "target", "postfx"]
                .contains(&top_level_module(&name))
            {
                assert!(
                    !library_code(&text, false).contains("wgpu::Queue"),
                    "{name} names a queue type"
                );
            }
        }
    }

    #[test]
    fn no_panicking_shortcuts_in_library_code() {
        for (name, text) in sources() {
            let code = library_code(&text, false);
            let calls = forbidden_calls(&code, PANICKING_CALLS);
            assert!(calls.is_empty(), "{name} contains {calls:?}");
        }
    }

    #[test]
    fn production_after_gated_import_field_helper_and_module_is_scanned() {
        let text = r##"
#[cfg(test)]
use test_support::{test_only, staging::StagingBelt};
pub struct Example {
    #[cfg(test)]
    pub test_handle: wgpu::Buffer,
    pub live_handle: wgpu::TextureView,
}
impl Example {
    #[cfg(test)]
    #[allow(dead_code)]
    fn test_helper(&self) {
        let quoted = r#" } "#;
        let character = '}';
        /*} /* nested */ } */
        Some(quoted).unwrap();
    }
    pub fn queue(&self) -> &wgpu::Queue {
        self.handle.expect("production queue")
    }
}
#[cfg(test)]
mod tests {
    pub fn test_device() -> wgpu::Device { panic!("test-only device") }
}
pub fn after_module() { queue.submit([]); }
"##;
        let code = library_code(text, false);
        assert_eq!(forbidden_calls(&code, QUEUE_CALLS), [(26, ".submit(")]);
        assert_eq!(forbidden_calls(&code, PANICKING_CALLS), [(19, ".expect(")]);
        assert!(code.contains("wgpu::Queue"));
        let violations = surface_violations("ext/nested/example.rs", text);
        assert_eq!(violations.len(), 2, "{violations:?}");
        assert!(violations.iter().any(|item| item.contains("live_handle")));
        assert!(violations.iter().any(|item| item.contains("fn queue")));
        assert!(code.contains("fn after_module"));
    }

    #[test]
    fn cfg_and_trusted_markers_in_literals_do_not_hide_production() {
        let text = r##"
const TEST_LOOKALIKE: &str = r#"
#[cfg(test)]
// trusted: begin
"#;
#[cfg(any(test, feature = "experimental-metal"))]
pub fn available() -> wgpu::Buffer { panic!("production") }
// trusted: end
#[cfg(all(test, feature = "experimental-metal"))]
pub fn experimental_test() -> wgpu::Device { panic!("test") }
/* #[cfg(test)] */
pub fn still_available() -> wgpu::Texture { todo!() }
"##;
        let code = library_code(text, false);
        assert_eq!(
            forbidden_calls(&code, PANICKING_CALLS),
            [(7, "panic!("), (12, "todo!(")]
        );
        let violations = surface_violations("ext/nested/example.rs", text);
        assert_eq!(violations.len(), 2, "{violations:?}");
        assert!(violations.iter().any(|item| item.contains("fn available")));
        assert!(
            violations
                .iter()
                .any(|item| item.contains("fn still_available"))
        );
    }

    #[test]
    fn streaming_production_and_separate_test_files_are_identified() {
        let files = sources();
        let source =
            |path: &str| -> &str { &files.iter().find(|(name, _)| name == path).expect(path).1 };
        for (path, production) in [
            ("streaming/texture.rs", "pub use stats::"),
            ("streaming/texture/load.rs", "fn touch_view"),
            ("streaming/texture/selection.rs", "fn select"),
            ("streaming/session/pages.rs", "fn notify_service"),
            ("renderer/mod.rs", "fn create_feature_passes"),
            ("renderer/workers.rs", "fn run_jobs"),
        ] {
            assert!(
                library_code(source(path), false).contains(production),
                "{path}: {production}"
            );
        }
        for path in [
            "renderer/ibl/cooked/tests.rs",
            "renderer/materials/tests.rs",
            "renderer/scratch_tests.rs",
            "streaming/scheduler/tests.rs",
            "streaming/session/textures/tests.rs",
            "streaming/texture/load/playback_tests.rs",
            "streaming/texture/load/playback_tests/keep_tail_tests.rs",
            "streaming/texture/load/playback_tests/recovery.rs",
            "streaming/texture/load/tests.rs",
        ] {
            assert!(
                library_code(source(path), false).trim().is_empty(),
                "{path}"
            );
        }
    }

    /// The single-file modules of the restricted surface. All of `ext/` is scanned too.
    const RESTRICTED_FILES: &[&str] = &["hooks.rs", "postfx.rs", "material.rs"];

    fn is_restricted_source(name: &str) -> bool {
        name.starts_with("ext/") || RESTRICTED_FILES.contains(&name)
    }

    /// wgpu types that are objects: each leads to its device and queue (or
    /// is one), so the restricted surface must not hand one out.
    const WGPU_OBJECTS: &[&str] = &[
        "Device",
        "Queue",
        "Buffer",
        "BufferSlice",
        "Texture",
        "TextureView",
        "Sampler",
        "BindGroup",
        "BindGroupLayout",
        "PipelineLayout",
        "RenderPipeline",
        "ComputePipeline",
        "ShaderModule",
        "CommandEncoder",
        "CommandBuffer",
        "RenderPass",
        "ComputePass",
        "RenderBundle",
        "RenderBundleEncoder",
        "QuerySet",
        "Surface",
        "SurfaceTexture",
        "Adapter",
        "Instance",
        "Blas",
        "Tlas",
        "ExternalTexture",
    ];

    /// Functions whose *parameters* may name wgpu objects: wrapping a raw
    /// object is safe (only its holder can), unwrapping is not.
    const WRAPPING: &[(&str, &str)] = &[
        ("ext/recorder/mod.rs", "new"),
        ("ext/resource.rs", "new"),
        ("material.rs", "new"),
    ];

    /// The first wgpu object type `text` names (`wgpu::Buffer`, not
    /// `wgpu::BufferUsages`).
    fn wgpu_object(text: &str) -> Option<&'static str> {
        text.match_indices("wgpu::").find_map(|(at, prefix)| {
            let rest = &text[at + prefix.len()..];
            let name: String = rest
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            WGPU_OBJECTS.iter().copied().find(|object| *object == name)
        })
    }

    /// The public function signatures (name, text up to the body) and
    /// public fields of `text`'s library code, outside `// trusted: begin`
    /// … `// trusted: end`.
    fn public_surface(text: &str) -> (Vec<(String, String)>, Vec<String>) {
        let code = library_code(text, true);
        let mut functions = Vec::new();
        for (at, _) in code
            .match_indices("pub fn ")
            .chain(code.match_indices("pub unsafe fn "))
        {
            let signature = &code[at..];
            let end = signature.find(['{', ';']).unwrap_or(signature.len());
            let signature = &signature[..end];
            let name = signature
                .split("fn ")
                .nth(1)
                .unwrap_or("")
                .split(['(', '<'])
                .next()
                .unwrap_or("")
                .trim()
                .to_owned();
            functions.push((name, signature.to_owned()));
        }
        let fields = code
            .lines()
            .map(str::trim)
            .filter(|line| {
                line.strip_prefix("pub ").is_some_and(|rest| {
                    let ident = rest
                        .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                        .next()
                        .unwrap_or("");
                    !ident.is_empty()
                        && rest[ident.len()..].starts_with(':')
                        && !rest[ident.len()..].starts_with("::")
                })
            })
            .map(str::to_owned)
            .collect();
        (functions, fields)
    }

    /// The violations of the restricted surface rule in `file`'s `text`.
    fn surface_violations(file: &str, text: &str) -> Vec<String> {
        let (functions, fields) = public_surface(text);
        let mut violations = Vec::new();
        for (name, signature) in functions {
            let checked = if WRAPPING.contains(&(file, name.as_str())) {
                signature.split("->").nth(1).unwrap_or("")
            } else {
                signature.as_str()
            };
            if let Some(object) = wgpu_object(checked) {
                violations.push(format!("{file}: `{signature}` names wgpu::{object}"));
            }
        }
        for field in fields {
            if let Some(object) = wgpu_object(&field) {
                violations.push(format!("{file}: `{field}` names wgpu::{object}"));
            }
        }
        violations
    }

    #[test]
    fn the_surface_rule_sees_what_it_must() {
        let bad = "pub fn f(device: &wgpu::Device) {}\npub struct S {\n    pub view: &'a wgpu::TextureView,\n}\n\
                   pub fn g(&self) -> Option<&wgpu::Buffer>;\npub fn new(x: wgpu::Sampler) -> wgpu::BindGroup {}";
        assert_eq!(surface_violations("ext/resource.rs", bad).len(), 4, "{bad}");
        let good = "pub fn f(format: wgpu::TextureFormat, d: &wgpu::BufferDescriptor<'_>) {}\n\
                    pub(crate) fn g(device: &wgpu::Device) {}\npub(crate) raw: wgpu::Buffer,\n\
                    pub fn new(device: &'a wgpu::Device) -> Self {}\n\
                    // trusted: begin\npub unsafe fn raw(&self) -> &wgpu::Buffer {}\n// trusted: end\n\
                    /// pub fn doc(d: &wgpu::Device)\n";
        for &(file, _) in WRAPPING {
            assert!(surface_violations(file, good).is_empty(), "{file}");
            assert_eq!(surface_violations(file, bad).len(), 4, "{file}: {bad}");
        }
        // The allowance is per exact path.
        for file in ["hooks.rs", "ext/recorder/pass.rs", "ext/nested/resource.rs"] {
            assert_eq!(surface_violations(file, good).len(), 1, "{file}");
        }
    }

    /// The restricted extension surface (`ext`, frame hooks, the postfx
    /// helpers and materials, which hooks reach through the scene) hands out
    /// no wgpu object outside the `// trusted:` regions, whose items are
    /// `unsafe` or take the objects as input. This guards our own API; what
    /// downstream code can do follows from the types.
    #[test]
    fn restricted_surface_names_no_wgpu_object() {
        let sources = sources();
        let mut seen = 0;
        for file in RESTRICTED_FILES {
            assert!(sources.iter().any(|(name, _)| name == file), "{file}");
        }
        for (file, text) in sources
            .iter()
            .filter(|(name, _)| is_restricted_source(name))
        {
            let (functions, fields) = public_surface(text);
            seen += functions.len() + fields.len();
            let violations = surface_violations(file, text);
            assert!(violations.is_empty(), "{violations:#?}");
        }
        assert!(seen > 80, "the scan saw the surface ({seen} items)");
    }

    #[test]
    fn the_surface_rule_scans_every_extension_source() {
        let sources = sources();
        let extensions: Vec<_> = sources
            .iter()
            .filter(|(name, _)| is_restricted_source(name) && top_level_module(name) == "ext")
            .collect();
        for file in [
            "ext/descriptors.rs",
            "ext/handles.rs",
            "ext/mod.rs",
            "ext/recorder/mod.rs",
            "ext/recorder/pass.rs",
            "ext/resource.rs",
            "ext/staging.rs",
            "ext/validation.rs",
        ] {
            assert!(extensions.iter().any(|(name, _)| name == file), "{file}");
        }
        for (file, text) in extensions {
            let fixture = format!(
                "{text}\n#[cfg(test)]\nmod test_only {{}}\n\
                                  pub fn leak() -> wgpu::Device {{}}"
            );
            let violations = surface_violations(file, &fixture);
            assert_eq!(violations.len(), 1, "{file}: {violations:?}");
            assert!(violations[0].starts_with(file), "{violations:?}");
        }
    }

    /// The versions of package `name` in the workspace lockfile (`None`
    /// outside the repository, e.g. in a packaged crate).
    fn locked(name: &str) -> Option<Vec<String>> {
        let lock = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../Cargo.lock");
        let text = std::fs::read_to_string(lock).ok()?;
        let wanted = format!("name = \"{name}\"");
        Some(
            text.split("[[package]]")
                .filter(|package| package.lines().any(|line| line.trim() == wanted))
                .filter_map(|package| {
                    let line = package.lines().find(|l| l.starts_with("version = "))?;
                    Some(line["version = ".len()..].trim_matches('"').to_owned())
                })
                .collect(),
        )
    }

    /// The restricted surface is sound because no wgpu object is handed
    /// out, and the trusted contract is written against what wgpu objects
    /// can reach (every one reaches the queue in 31.0.1). A new wgpu can add
    /// routes or close them: re-audit before moving the pin.
    #[test]
    fn the_resolved_wgpu_is_the_audited_one() {
        for name in ["wgpu", "wgpu-core"] {
            let Some(versions) = locked(name) else {
                return;
            };
            assert_eq!(
                versions,
                ["31.0.1"],
                "{name}: the restricted extension boundary was audited against wgpu 31.0.1 only; \
                 follow the wgpu upgrade checklist in docs/architecture.md (re-run the route of \
                 tests/gpu_extension_boundary.rs and re-check the trusted contract) before \
                 changing the pin"
            );
        }
    }
}
