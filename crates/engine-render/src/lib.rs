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
//!   compute. Custom WGSL material shaders follow the interface documented
//!   in [`shader`] and in the header of the built-in shaders.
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

mod context;
mod convert;
mod draw_list;
mod engine;
mod error;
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
mod surface;
mod target;
mod texture;
mod timing;
mod uniforms;
mod upload;

pub use context::{
    require_immediates, require_passthrough_shaders, GpuCapabilities, GpuConfig, GpuContext,
    GpuErrors, LimitsPolicy,
};
pub use convert::{index_format, topology, vertex_attributes, vertex_format};
pub use engine::{Engine, EngineConfig, FrameOutcome, SkipReason};
pub use engine_core::{FramePacing, FrameScheduler, RenderMode};
pub use error::{GpuError, RenderError, SceneError, ShaderError};
pub use handle::{
    BufferHandle, LightHandle, MaterialHandle, MeshHandle, NodeHandle, Scoped, ShaderHandle,
    TextureHandle,
};
pub use hooks::{FrameContext, FrameHooks, FrameStage, FrameStages, NoHooks};
pub use material::{
    BlendMode, CullMode, DepthCompare, FrontFace, Material, PbrMaterial, RawBindGroup, RenderState,
};
pub use offscreen::{padded_bytes_per_row, OffscreenTarget};
pub use pipeline::TargetKey;
pub use postfx::{
    ComputeTask, FullscreenPass, FullscreenPassDesc, FULLSCREEN_OUTPUT_WGSL, FULLSCREEN_VERTEX_WGSL,
};
pub use renderer::{
    needs_manual_srgb, EncodedFrame, EncodedFrames, RenderSettings, RenderStats, Renderer,
    ResourceCounts, ToneMapping, HDR_FORMAT, MAX_BLOOM_LEVELS, TONE_MAPPING_WGSL,
};
pub use scene::{
    AmbientOcclusion, Bloom, Environment, EnvironmentSource, ImmediateData, InstanceTransform, Lod,
    LodLevel, MeshInfo, MeshUsage, Node, ResourceRetention, Scene, ShadowSettings, TextureInfo,
    DEFAULT_LOD_HYSTERESIS,
};
pub use surface::{
    acquire_action, AcquireAction, AcquireOutcome, AcquireStatus, RenderSurface, SurfaceConfig,
    SurfaceFrame, MAX_CONSECUTIVE_LOST,
};
pub use target::{normalize_sample_count, FrameTarget};
pub use texture::{
    mip_level_count, texture_format, AddressMode, FilterMode, SamplerDesc, TextureOptions,
};
pub use uniforms::{
    FrameGlobals, InstanceRecord, LocalLightRecord, PbrParams, StandardParams, FRAME_GLOBALS_SIZE,
    INSTANCE_STRIDE, MAX_LOCAL_LIGHTS, MAX_LOCAL_SHADOW_LAYERS, MAX_SHADOW_CASCADES,
    MAX_TILED_LIGHTS, PBR_FLAG_NORMAL_MAP,
};
pub use upload::{TextureRegion, UploadQueue, UploadStats};

/// The types most applications need, plus [`engine_core::prelude`].
pub mod prelude {
    pub use crate::{
        BlendMode, BufferHandle, CullMode, Engine, EngineConfig, FrameContext, FrameHooks,
        FrameOutcome, FrameTarget, GpuConfig, GpuContext, ImmediateData, InstanceTransform,
        LightHandle, Lod, LodLevel, Material, MaterialHandle, MeshHandle, MeshUsage, Node,
        NodeHandle, OffscreenTarget, PbrMaterial, RenderError, RenderSettings, RenderStats,
        Renderer, Scene, ShaderHandle, SkipReason, TextureHandle, TextureOptions, ToneMapping,
        UploadQueue,
    };
    pub use engine_core::prelude::*;
}

#[cfg(test)]
mod source_rules {
    //! Repository rules checked against the source text.

    use std::path::Path;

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

    /// The top-level module file a source belongs to: `renderer/mod.rs`
    /// and `renderer/sync.rs` both belong to `renderer.rs`.
    fn module_file(name: &str) -> String {
        match name.split_once('/') {
            Some((module, _)) => format!("{module}.rs"),
            None => name.to_owned(),
        }
    }

    /// Strips `#[cfg(test)]` modules (everything from the first
    /// `#[cfg(test)]` on; test modules sit at the end of each file) and
    /// line comments.
    fn library_code(text: &str) -> String {
        let code = text.split("#[cfg(test)]").next().unwrap_or("");
        code.lines()
            .map(|l| l.split("//").next().unwrap_or(""))
            .collect::<Vec<_>>()
            .join("\n")
    }

    #[test]
    fn queue_calls_only_in_allowed_files() {
        for (name, text) in sources() {
            if ALLOWED.contains(&name.as_str()) {
                continue;
            }
            let code = library_code(&text);
            for call in QUEUE_CALLS {
                assert!(
                    !code.contains(call),
                    "{name} contains `{call}`; queue access belongs in {ALLOWED:?}"
                );
            }
        }
    }

    #[test]
    fn renderer_never_names_the_queue() {
        for (name, text) in sources() {
            if [
                "renderer.rs",
                "hooks.rs",
                "pipeline.rs",
                "target.rs",
                "postfx.rs",
            ]
            .contains(&module_file(&name).as_str())
            {
                assert!(
                    !library_code(&text).contains("wgpu::Queue"),
                    "{name} names a queue type"
                );
            }
        }
    }

    #[test]
    fn no_panicking_shortcuts_in_library_code() {
        for (name, text) in sources() {
            let code = library_code(&text);
            for pattern in [
                ".unwrap()",
                ".expect(",
                "panic!(",
                "unreachable!(",
                "todo!(",
            ] {
                assert!(!code.contains(pattern), "{name} contains `{pattern}`");
            }
        }
    }
}
