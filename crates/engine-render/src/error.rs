//! Error types.
//!
//! Every fallible operation of the crate returns one of these enums; GPU
//! validation problems are captured and reported through them (or through
//! [`GpuErrors`](crate::GpuErrors)) instead of panicking.

use std::fmt;

use engine_core::{ImageError, MeshError};

/// Errors raised while creating the GPU instance, adapter, device or surface.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GpuError {
    /// No adapter matched the request (no GPU, or no compatible backend).
    NoAdapter(String),
    /// The adapter refused to create a device with the requested features
    /// and limits.
    RequestDevice(String),
    /// The surface could not be created from the window or layer.
    CreateSurface(String),
    /// The adapter cannot present to the surface.
    SurfaceUnsupported,
}

impl fmt::Display for GpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GpuError::NoAdapter(msg) => write!(f, "no suitable GPU adapter: {msg}"),
            GpuError::RequestDevice(msg) => write!(f, "device request failed: {msg}"),
            GpuError::CreateSurface(msg) => write!(f, "surface creation failed: {msg}"),
            GpuError::SurfaceUnsupported => {
                f.write_str("the adapter cannot present to the surface")
            }
        }
    }
}

impl std::error::Error for GpuError {}

/// Errors raised while validating WGSL shader source.
///
/// Shaders are parsed and validated on the CPU (with naga) before they ever
/// reach a device, so bad WGSL is reported here instead of panicking inside
/// the driver.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ShaderError {
    /// The source is not valid WGSL syntax.
    Parse {
        /// Shader name.
        name: String,
        /// Formatted diagnostic (with source excerpt).
        message: String,
    },
    /// The source parsed but failed semantic validation.
    Validation {
        /// Shader name.
        name: String,
        /// Formatted diagnostic (with source excerpt).
        message: String,
    },
    /// A required entry point is missing or ambiguous.
    MissingEntryPoint {
        /// Shader name.
        name: String,
        /// The stage (`"vertex"`, `"fragment"`, `"compute"`) or entry point
        /// name that was looked for.
        stage: String,
    },
    /// The shader does not follow the engine's bind group or vertex input
    /// contract.
    Interface {
        /// Shader name.
        name: String,
        /// What is wrong.
        message: String,
    },
    /// The device rejected the shader or pipeline (backend compilation or
    /// pipeline validation error).
    Device {
        /// Shader name.
        name: String,
        /// The device's error message.
        message: String,
    },
}

impl fmt::Display for ShaderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ShaderError::Parse { name, message } => {
                write!(f, "shader `{name}` failed to parse:\n{message}")
            }
            ShaderError::Validation { name, message } => {
                write!(f, "shader `{name}` failed validation:\n{message}")
            }
            ShaderError::MissingEntryPoint { name, stage } => {
                write!(f, "shader `{name}` has no unique {stage} entry point")
            }
            ShaderError::Interface { name, message } => {
                write!(
                    f,
                    "shader `{name}` violates the engine interface: {message}"
                )
            }
            ShaderError::Device { name, message } => {
                write!(f, "the device rejected shader `{name}`: {message}")
            }
        }
    }
}

impl std::error::Error for ShaderError {}

/// Errors raised by [`Scene`](crate::Scene) mutations.
#[derive(Clone, Debug, PartialEq)]
pub enum SceneError {
    /// The handle does not refer to a live resource of this scene: it was
    /// removed, or was never issued for that slot. A handle of another scene
    /// is reported only when it happens not to match a live resource here;
    /// it can just as well refer to a different resource of this scene (see
    /// [Handles are scene-local](crate::Scoped#handles-are-scene-local)).
    StaleHandle,
    /// A [`Scoped`](crate::Scoped) handle of another scene was given to
    /// [`Scene::resolve`](crate::Scene::resolve).
    ForeignHandle,
    /// The mesh data is inconsistent.
    InvalidMesh(MeshError),
    /// The image data is inconsistent.
    InvalidImage(ImageError),
    /// A mesh attribute uses a shader location reserved for instance data
    /// (11..=15) or beyond the supported range.
    ReservedLocation {
        /// The offending location.
        location: u32,
    },
    /// Partial vertex updates require a mesh added with
    /// [`MeshUsage::Dynamic`](crate::MeshUsage::Dynamic).
    NotDynamic,
    /// A partial update does not fit inside the resource.
    OutOfRange {
        /// First byte written.
        offset: u64,
        /// Bytes written.
        len: u64,
        /// Size of the resource in bytes.
        size: u64,
    },
    /// A partial update is not aligned to 4 bytes (required by the GPU).
    Unaligned {
        /// First byte written.
        offset: u64,
        /// Bytes written.
        len: u64,
    },
    /// The material description is invalid.
    InvalidMaterial(String),
    /// Built-in shaders cannot be removed.
    BuiltinShader,
    /// Per-node immediate data must be 4 to
    /// [`MAX_IMMEDIATE_SIZE`](crate::shader::MAX_IMMEDIATE_SIZE) bytes long
    /// and a multiple of 4.
    InvalidImmediateData {
        /// Length of the rejected data in bytes.
        len: usize,
    },
}

impl fmt::Display for SceneError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SceneError::StaleHandle => f.write_str("the handle does not refer to a live resource"),
            SceneError::ForeignHandle => f.write_str("the handle belongs to another scene"),
            SceneError::InvalidMesh(e) => write!(f, "invalid mesh: {e}"),
            SceneError::InvalidImage(e) => write!(f, "invalid image: {e}"),
            SceneError::ReservedLocation { location } => write!(
                f,
                "mesh attribute location {location} is reserved (mesh attributes must use 0..=10)"
            ),
            SceneError::NotDynamic => {
                f.write_str("partial vertex updates require a mesh with MeshUsage::Dynamic")
            }
            SceneError::OutOfRange { offset, len, size } => write!(
                f,
                "update of {len} bytes at offset {offset} exceeds the resource size {size}"
            ),
            SceneError::Unaligned { offset, len } => write!(
                f,
                "update of {len} bytes at offset {offset} is not 4-byte aligned"
            ),
            SceneError::InvalidMaterial(msg) => write!(f, "invalid material: {msg}"),
            SceneError::BuiltinShader => f.write_str("built-in shaders cannot be removed"),
            SceneError::InvalidImmediateData { len } => write!(
                f,
                "immediate data of {len} bytes must be 4 to {} bytes and a multiple of 4",
                crate::shader::MAX_IMMEDIATE_SIZE
            ),
        }
    }
}

impl std::error::Error for SceneError {}

impl From<MeshError> for SceneError {
    fn from(e: MeshError) -> Self {
        SceneError::InvalidMesh(e)
    }
}

impl From<ImageError> for SceneError {
    fn from(e: ImageError) -> Self {
        SceneError::InvalidImage(e)
    }
}

/// Errors raised while encoding, submitting or reading back frames.
#[derive(Clone, Debug, PartialEq)]
pub enum RenderError {
    /// Instance/adapter/device/surface creation failed.
    Gpu(GpuError),
    /// A scene operation failed.
    Scene(SceneError),
    /// A shader or pipeline could not be created.
    Shader(ShaderError),
    /// The render target is unusable (zero or oversized dimensions,
    /// unsupported format).
    InvalidTarget(String),
    /// [`Renderer::encode`](crate::Renderer::encode) was called twice with
    /// the same [`UploadQueue`](crate::UploadQueue) without flushing it in
    /// between. Per-frame data of the first frame would be overwritten.
    PendingUploads,
    /// A staged buffer write is not 4-byte aligned.
    Unaligned {
        /// Byte offset in the destination buffer.
        offset: u64,
        /// Length of the write.
        len: u64,
    },
    /// The GPU device was lost. Call
    /// [`Engine::recover_device`](crate::Engine::recover_device) (or
    /// recreate the device and call
    /// [`Renderer::invalidate_device`](crate::Renderer::invalidate_device)).
    DeviceLost,
    /// The presentation surface was lost and could not be recovered by
    /// reconfiguring it. Create a new surface
    /// ([`Engine::replace_surface`](crate::Engine::replace_surface)).
    SurfaceLost,
    /// The surface reported an unrecoverable error.
    SurfaceFatal(String),
    /// A GPU validation error was captured.
    Validation(String),
    /// A resource could not be (re)created because its CPU data was
    /// released ([`ResourceRetention::ReleaseAfterUpload`](crate::ResourceRetention)).
    ResourceUnavailable(String),
    /// Reading back pixels failed.
    Readback(String),
    /// A [`FrameHooks`](crate::FrameHooks) stage failed, or hooks that
    /// record stages were given to
    /// [`Renderer::encode`](crate::Renderer::encode), which makes one
    /// command buffer only (use
    /// [`Renderer::encode_frame`](crate::Renderer::encode_frame)). The frame
    /// is not produced.
    Hook(String),
    /// A restricted extension operation was refused (see
    /// [`ext`](crate::ext#device-generations)): a handle of an earlier
    /// device, kept across device loss, or a write or range the GPU would
    /// reject. Nothing was recorded or staged for it; the frame is still
    /// produced. The message names the handle.
    Extension(String),
}

impl fmt::Display for RenderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RenderError::Gpu(e) => e.fmt(f),
            RenderError::Scene(e) => e.fmt(f),
            RenderError::Shader(e) => e.fmt(f),
            RenderError::InvalidTarget(msg) => write!(f, "invalid render target: {msg}"),
            RenderError::PendingUploads => {
                f.write_str("encode called again before the previous frame's uploads were flushed")
            }
            RenderError::Unaligned { offset, len } => write!(
                f,
                "buffer write of {len} bytes at offset {offset} is not 4-byte aligned"
            ),
            RenderError::DeviceLost => f.write_str("the GPU device was lost"),
            RenderError::SurfaceLost => f.write_str("the presentation surface was lost"),
            RenderError::SurfaceFatal(msg) => write!(f, "surface error: {msg}"),
            RenderError::Validation(msg) => write!(f, "GPU validation error: {msg}"),
            RenderError::ResourceUnavailable(msg) => write!(f, "resource unavailable: {msg}"),
            RenderError::Readback(msg) => write!(f, "readback failed: {msg}"),
            RenderError::Hook(msg) => write!(f, "frame hook failed: {msg}"),
            RenderError::Extension(msg) => write!(f, "extension operation refused: {msg}"),
        }
    }
}

impl std::error::Error for RenderError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            RenderError::Gpu(e) => Some(e),
            RenderError::Scene(e) => Some(e),
            RenderError::Shader(e) => Some(e),
            _ => None,
        }
    }
}

impl From<GpuError> for RenderError {
    fn from(e: GpuError) -> Self {
        RenderError::Gpu(e)
    }
}

impl From<SceneError> for RenderError {
    fn from(e: SceneError) -> Self {
        RenderError::Scene(e)
    }
}

impl From<ShaderError> for RenderError {
    fn from(e: ShaderError) -> Self {
        RenderError::Shader(e)
    }
}
