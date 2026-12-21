//! The constants and `#[repr(C)]` structures of `include/w3d_engine.h`, field for field.
//!
//! Every enumeration of the header is a `u32` here, with one constant per enumerator: a value
//! that comes from C is checked against the constants and never turned into a Rust enum by a
//! transmute. Structures that C fills in (configurations and descriptions) hold its `bool`
//! fields as `u8`, so that any byte is a valid value (non-zero is true); structures that this
//! library fills in use `bool`.
use std::ffi::c_void;

/// Defines constants, and the list of all of them that the header conformance test compares
/// with the header.
macro_rules! constants {
    ($( $(#[$meta:meta])* $name:ident : $ty:ty = $value:expr; )*) => {
        $( $(#[$meta])* pub const $name: $ty = $value; )*

        /// Every constant of the header, by name, as a `u64`. For the conformance test.
        #[doc(hidden)]
        pub const ALL_CONSTANTS: &[(&str, u64)] = &[$( (stringify!($name), $value as u64) ),*];
    };
}

/// A status code: one of the `W3D_STATUS_*` constants.
pub type W3DStatus = u32;
/// A handle of an engine.
pub type W3DEngine = u64;
/// A handle of a surface (one attachment of an engine to a layer).
pub type W3DSurface = u64;
/// A handle of a mesh.
pub type W3DMesh = u64;
/// A handle of a texture.
pub type W3DTexture = u64;
/// A handle of an application storage buffer.
pub type W3DBuffer = u64;
/// A handle of a shader.
pub type W3DShader = u64;
/// A handle of a material.
pub type W3DMaterial = u64;
/// A handle of a node.
pub type W3DNode = u64;
/// A handle of a local (point or spot) light.
pub type W3DLight = u64;

constants! {
    /// ABI revision of this library.
    W3D_ABI_VERSION: u32 = 1;

    /// Version of the additive, size-checked mobile structures.
    W3D_MOBILE_STRUCT_VERSION: u32 = 1;
    /// Immutable built-in metallic-roughness shader.
    W3D_SHADER_PBR: u64 = 0xFFFF_FFFF_0000_0003;
    /// Cull finite built-in draws outside the camera frustum.
    W3D_PROFILE_FRUSTUM_CULLING: u32 = 16;
    /// No depth buffer.
    W3D_PROFILE_DEPTH_NONE: u32 = 0;
    /// 32-bit floating depth.
    W3D_PROFILE_DEPTH_DEPTH32_FLOAT: u32 = 1;
    /// At least 24 depth bits.
    W3D_PROFILE_DEPTH_DEPTH24_PLUS: u32 = 2;
    /// Depth and 8-bit stencil.
    W3D_PROFILE_DEPTH_DEPTH24_PLUS_STENCIL8: u32 = 3;
    /// Floating depth and 8-bit stencil.
    W3D_PROFILE_DEPTH_DEPTH32_FLOAT_STENCIL8: u32 = 4;
    /// 16-bit normalized depth.
    W3D_PROFILE_DEPTH_DEPTH16_UNORM: u32 = 5;
    /// No tone mapping.
    W3D_PROFILE_TONE_NONE: u32 = 0;
    /// Exposure then clamp.
    W3D_PROFILE_TONE_CLAMP: u32 = 1;
    /// Reinhard curve.
    W3D_PROFILE_TONE_REINHARD: u32 = 2;
    /// ACES filmic fit.
    W3D_PROFILE_TONE_ACES: u32 = 3;
    /// Khronos PBR Neutral.
    W3D_PROFILE_TONE_NEUTRAL: u32 = 4;
    /// World-space CPU grid.
    W3D_PROFILE_LIGHTING_WORLD_GRID: u32 = 0;
    /// CPU-built view clusters.
    W3D_PROFILE_LIGHTING_VIEW_CPU: u32 = 1;
    /// GPU-built view clusters.
    W3D_PROFILE_LIGHTING_VIEW_GPU: u32 = 2;
    /// Evaluate all selected lights.
    W3D_PROFILE_LIGHTING_EXHAUSTIVE: u32 = 3;
    /// Requested route in effect.
    W3D_PROFILE_LIGHTING_FALLBACK_NONE: u32 = 0;
    /// Shared shader interface required.
    W3D_PROFILE_LIGHTING_FALLBACK_SHARED_INTERFACE: u32 = 1;
    /// Unsupported projection.
    W3D_PROFILE_LIGHTING_FALLBACK_PROJECTION: u32 = 2;
    /// View grid limit.
    W3D_PROFILE_LIGHTING_FALLBACK_GRID_LIMIT: u32 = 3;
    /// Compute unavailable.
    W3D_PROFILE_LIGHTING_FALLBACK_COMPUTE_SUPPORT: u32 = 4;
    /// Compute allocation or creation failed.
    W3D_PROFILE_LIGHTING_FALLBACK_COMPUTE_CREATION: u32 = 5;
    /// Mask creation failed.
    W3D_PROFILE_LIGHTING_FALLBACK_MASK_CREATION: u32 = 6;
    /// No local lights to cluster.
    W3D_PROFILE_LIGHTING_FALLBACK_NO_LOCAL_LIGHTS: u32 = 7;
    /// Existing grid inapplicable.
    W3D_PROFILE_LIGHTING_FALLBACK_WORLD_GRID: u32 = 8;
    /// Scene payload and arena cap.
    W3D_PROFILE_BUDGET_SCENE_CPU: u32 = 1;
    /// Ordinary upload cap per frame.
    W3D_PROFILE_BUDGET_ORDINARY_UPLOAD: u32 = 2;
    /// Stream staging cap per frame.
    W3D_PROFILE_BUDGET_STREAM_UPLOAD: u32 = 4;
    /// Logical ordinary GPU cap.
    W3D_PROFILE_BUDGET_RENDERER_GPU: u32 = 8;
    /// Material pipeline entry cap.
    W3D_PROFILE_BUDGET_MATERIAL_PIPELINES: u32 = 16;
    /// Retained idle upload capacity.
    W3D_PROFILE_BUDGET_IDLE_UPLOAD: u32 = 32;
    /// Target stream residence under pressure.
    W3D_PROFILE_BUDGET_PRESSURE_STREAM: u32 = 64;
    /// Ordered payload target.
    W3D_PROFILE_STREAM_UPLOAD_BUDGET: u32 = 1;
    /// Cap on retained dropped uploads.
    W3D_PROFILE_STREAM_DEFERRED_LIMIT: u32 = 2;
    /// A profile was requested.
    W3D_PROFILE_REPORT_AVAILABLE: u32 = 1;
    /// No frame for this request yet.
    W3D_PROFILE_REPORT_PENDING: u32 = 2;
    /// Matching frame evidence is available.
    W3D_PROFILE_REPORT_FRAME: u32 = 4;
    /// Effective per-feature report is available.
    W3D_PROFILE_REPORT_FEATURES: u32 = 8;
    /// Effective light culling is available.
    W3D_PROFILE_REPORT_LIGHTING: u32 = 16;
    /// Hard-budget failure is available.
    W3D_PROFILE_REPORT_BUDGET_VIOLATION: u32 = 32;
    /// A stream session was attached in this frame.
    W3D_PROFILE_REPORT_STREAM_ATTACHED: u32 = 64;
    /// Actual presentation evidence is available.
    W3D_PROFILE_REPORT_PRESENTATION: u32 = 128;
    /// The violation supplied a cap.
    W3D_PROFILE_REPORT_BUDGET_CAP: u32 = 256;
    /// The violation supplied a prospective size.
    W3D_PROFILE_REPORT_BUDGET_REQUIRED: u32 = 512;
    /// No refusal.
    W3D_PROFILE_REFUSAL_NONE: u32 = 0;
    /// Invalid render settings.
    W3D_PROFILE_REFUSAL_SETTINGS: u32 = 1;
    /// Invalid directional shadow settings.
    W3D_PROFILE_REFUSAL_SHADOWS: u32 = 2;
    /// Host cannot prove ordinary GPU retirement.
    W3D_PROFILE_REFUSAL_GPU_RETIREMENT: u32 = 3;
    /// Deferred cap requires the Apple host with CPU copies.
    W3D_PROFILE_REFUSAL_DEFERRED_LIMIT: u32 = 4;
    /// Profile upload target is zero.
    W3D_PROFILE_REFUSAL_UPLOAD_ALLOWANCE: u32 = 5;
    /// No new profile revision exists.
    W3D_PROFILE_REFUSAL_REVISION_EXHAUSTED: u32 = 6;
    /// No matching frame.
    W3D_PROFILE_FRAME_NONE: u32 = 0;
    /// Commands were recorded.
    W3D_PROFILE_FRAME_ENCODED: u32 = 1;
    /// The painter flushed admitted writes.
    W3D_PROFILE_FRAME_ADMITTED: u32 = 2;
    /// The queue returned positive submission evidence.
    W3D_PROFILE_FRAME_SUBMITTED: u32 = 3;
    /// Map disabled.
    W3D_PROFILE_SHADOW_DISABLED: u32 = 0;
    /// A shadow draw was recorded.
    W3D_PROFILE_SHADOW_RECORDED: u32 = 1;
    /// No positive shadow draw evidence.
    W3D_PROFILE_SHADOW_NO_DRAW_EVIDENCE: u32 = 2;
    /// No violation.
    W3D_PROFILE_LIMIT_NONE: u32 = 0;
    /// Scene CPU admission.
    W3D_PROFILE_LIMIT_SCENE_CPU: u32 = 1;
    /// Ordinary upload admission.
    W3D_PROFILE_LIMIT_ORDINARY_UPLOAD: u32 = 2;
    /// Renderer GPU admission.
    W3D_PROFILE_LIMIT_RENDERER_GPU: u32 = 3;
    /// Pipeline admission.
    W3D_PROFILE_LIMIT_MATERIAL_PIPELINES: u32 = 4;
    /// Unsupported budget scope.
    W3D_PROFILE_LIMIT_UNSUPPORTED: u32 = 5;
    /// Timestamp queries enabled.
    W3D_PROFILE_DEVICE_TIMESTAMPS: u32 = 1;
    /// Passthrough shader feature enabled.
    W3D_PROFILE_DEVICE_PASSTHROUGH_SHADERS: u32 = 2;
    /// Host has positive ordinary GPU retirement evidence.
    W3D_PROFILE_DEVICE_GPU_RETIREMENT: u32 = 4;
    /// Disable the depth test.
    W3D_TYPED_MATERIAL_NO_DEPTH_TEST: u32 = 1;
    /// Disable depth writes.
    W3D_TYPED_MATERIAL_NO_DEPTH_WRITE: u32 = 2;
    /// PBR alpha cutoff enabled. Standard masks always apply their cutoff.
    W3D_TYPED_MATERIAL_ALPHA_MASK: u32 = 4;
    /// 60 Hz, two-frame ordinary lead.
    W3D_CADENCE_PROFILE_QUALITY_60: u32 = 0;
    /// 60 Hz, one-frame ordinary lead.
    W3D_CADENCE_PROFILE_BALANCED_60: u32 = 1;
    /// 30 Hz, one-frame ordinary lead.
    W3D_CADENCE_PROFILE_SAVER_30: u32 = 2;
    /// No ordinary cadence target.
    W3D_CADENCE_PROFILE_ON_DEMAND: u32 = 3;
    /// Timing changes only on an explicit request.
    W3D_CADENCE_ADAPTATION_FIXED: u32 = 0;
    /// Allow lower cadence under power or thermal pressure.
    W3D_CADENCE_ADAPTATION_ADAPTIVE: u32 = 1;
    /// No thermal reading.
    W3D_CADENCE_THERMAL_UNKNOWN: u32 = 0;
    /// Nominal.
    W3D_CADENCE_THERMAL_NOMINAL: u32 = 1;
    /// Fair.
    W3D_CADENCE_THERMAL_FAIR: u32 = 2;
    /// Serious.
    W3D_CADENCE_THERMAL_SERIOUS: u32 = 3;
    /// Critical.
    W3D_CADENCE_THERMAL_CRITICAL: u32 = 4;
    /// Requested cadence is effective.
    W3D_CADENCE_REASON_REQUESTED: u32 = 0;
    /// Reduced for low power.
    W3D_CADENCE_REASON_LOW_POWER: u32 = 1;
    /// Reduced for heat.
    W3D_CADENCE_REASON_THERMAL: u32 = 2;
    /// Waiting for continuous cool observations.
    W3D_CADENCE_REASON_COOLING: u32 = 3;
    /// Host has published cadence observations.
    W3D_CADENCE_REPORT_AVAILABLE: u32 = 1;
    /// Live owner opted in to cadence.
    W3D_CADENCE_REPORT_EFFECTIVE: u32 = 2;
    /// Actual onscreen presentation is available.
    W3D_CADENCE_REPORT_PRESENTATION: u32 = 4;
    /// The post settings include bloom parameters.
    W3D_POST_SETTINGS_BLOOM: u32 = 1;
    /// Full-resolution AO estimator.
    W3D_POST_SSAO_FULL: u32 = 0;
    /// Half-resolution AO estimator.
    W3D_POST_SSAO_HALF: u32 = 1;
    /// The latest profile request includes explicit post settings.
    W3D_POST_REPORT_REQUESTED: u32 = 1;
    /// The matching frame recorded AO work.
    W3D_POST_REPORT_AO: u32 = 2;
    /// The matching frame recorded bloom work.
    W3D_POST_REPORT_BLOOM: u32 = 4;
    /// An unrecognized extension output code. Never an input value.
    W3D_MOBILE_UNKNOWN: u32 = 4294967295;
    /// The built-in unlit shader.
    W3D_SHADER_UNLIT: u64 = 0xFFFF_FFFF_0000_0001;
    /// The built-in lit shader.
    W3D_SHADER_STANDARD: u64 = 0xFFFF_FFFF_0000_0002;

    /// Success.
    W3D_STATUS_OK: u32 = 0;
    /// A handle is zero, stale, or belongs to another engine.
    W3D_STATUS_INVALID_HANDLE: u32 = 1;
    /// A pointer is null, a size is inconsistent, or a value is out of range.
    W3D_STATUS_INVALID_ARGUMENT: u32 = 2;
    /// Called from a thread other than the UI thread. Nothing was changed.
    W3D_STATUS_WRONG_THREAD: u32 = 3;
    /// Not available on this platform or in this build.
    W3D_STATUS_UNSUPPORTED: u32 = 4;
    /// The request is valid but cannot be honoured now.
    W3D_STATUS_REFUSED: u32 = 5;
    /// WGSL source failed validation.
    W3D_STATUS_SHADER_ERROR: u32 = 6;
    /// Mesh, image or material data failed validation.
    W3D_STATUS_INVALID_DATA: u32 = 7;
    /// A panic was caught at the boundary.
    W3D_STATUS_PANIC: u32 = 8;
    /// An unexpected internal failure.
    W3D_STATUS_INTERNAL: u32 = 9;

    /// `W3DAppPhase`: inactive.
    W3D_APP_PHASE_INACTIVE: u32 = 0;
    /// `W3DAppPhase`: in the background.
    W3D_APP_PHASE_BACKGROUND: u32 = 1;
    /// `W3DAppPhase`: active.
    W3D_APP_PHASE_ACTIVE: u32 = 2;

    /// `W3DCloseReason`: the application will resign active.
    W3D_CLOSE_REASON_RESIGN: u32 = 0;
    /// `W3DCloseReason`: the application entered the background.
    W3D_CLOSE_REASON_BACKGROUND: u32 = 1;

    /// `W3DSurfaceState`: no surface.
    W3D_SURFACE_STATE_NONE: u32 = 0;
    /// `W3DSurfaceState`: opening.
    W3D_SURFACE_STATE_OPENING: u32 = 1;
    /// `W3DSurfaceState`: running.
    W3D_SURFACE_STATE_RUNNING: u32 = 2;
    /// `W3DSurfaceState`: a resize waits for the surface's work to finish.
    W3D_SURFACE_STATE_RESIZE_PENDING: u32 = 3;
    /// `W3DSurfaceState`: the surface was lost.
    W3D_SURFACE_STATE_SURFACE_LOST: u32 = 4;
    /// `W3DSurfaceState`: the device was lost.
    W3D_SURFACE_STATE_DEVICE_LOST: u32 = 5;
    /// `W3DSurfaceState`: detaching.
    W3D_SURFACE_STATE_DETACHING: u32 = 6;
    /// `W3DSurfaceState`: dropped; `w3d_surface_destroy` will retire it.
    W3D_SURFACE_STATE_DROPPED: u32 = 7;
    /// `W3DSurfaceState`: dropped after GPU work ended with an error.
    W3D_SURFACE_STATE_DROPPED_WITH_ERROR: u32 = 8;
    /// `W3DSurfaceState`: kept for the rest of the process.
    W3D_SURFACE_STATE_RETAINED: u32 = 9;

    /// `W3DHalt`: rendering.
    W3D_HALT_NONE: u32 = 0;
    /// `W3DHalt`: GPU work is late; rendering resumes when it finishes.
    W3D_HALT_QUARANTINED: u32 = 1;
    /// `W3DHalt`: completion of some GPU work could not be proven.
    W3D_HALT_RETAINED: u32 = 2;
    /// `W3DHalt`: an unrecoverable error.
    W3D_HALT_FAILED: u32 = 3;
    /// `W3DHalt`: the render thread panicked.
    W3D_HALT_POISONED: u32 = 4;

    /// `W3DRefusal`: a surface was opened, or none was asked for.
    W3D_REFUSAL_NONE: u32 = 0;
    /// `W3DRefusal`: a surface is open already.
    W3D_REFUSAL_ALREADY_OPEN: u32 = 1;
    /// `W3DRefusal`: the host is halted.
    W3D_REFUSAL_HALTED: u32 = 2;
    /// `W3DRefusal`: a surface is detaching.
    W3D_REFUSAL_DETACHING: u32 = 3;
    /// `W3DRefusal`: the last closed epoch's GPU work is not proven finished.
    W3D_REFUSAL_NOT_CLOSED_OUT: u32 = 4;
    /// `W3DRefusal`: the application has not been active for the settle interval.
    W3D_REFUSAL_UNSETTLED: u32 = 5;
    /// `W3DRefusal`: the view is not shown.
    W3D_REFUSAL_NO_VIEW: u32 = 6;
    /// `W3DRefusal`: a lost surface is waiting to be retried.
    W3D_REFUSAL_SURFACE_RETRY: u32 = 7;

    /// `W3DDestroyResult`: still in use; call again later.
    W3D_DESTROY_REFUSED: u32 = 0;
    /// `W3DDestroyResult`: the layer was released.
    W3D_DESTROY_RETIRED: u32 = 1;
    /// `W3DDestroyResult`: released; GPU work had ended with an error.
    W3D_DESTROY_RETIRED_WITH_ERROR: u32 = 2;

    /// `W3DRenderMode`: one frame per tick.
    W3D_RENDER_MODE_CONTINUOUS: u32 = 1;
    /// `W3DRenderMode`: a frame only when something changed.
    W3D_RENDER_MODE_ON_DEMAND: u32 = 2;

    /// `W3DVertexSemantic`: position.
    W3D_VERTEX_SEMANTIC_POSITION: u32 = 0;
    /// `W3DVertexSemantic`: normal.
    W3D_VERTEX_SEMANTIC_NORMAL: u32 = 1;
    /// `W3DVertexSemantic`: tangent.
    W3D_VERTEX_SEMANTIC_TANGENT: u32 = 2;
    /// `W3DVertexSemantic`: texture coordinates.
    W3D_VERTEX_SEMANTIC_TEXCOORD: u32 = 3;
    /// `W3DVertexSemantic`: vertex colour.
    W3D_VERTEX_SEMANTIC_COLOR: u32 = 4;
    /// `W3DVertexSemantic`: application-defined.
    W3D_VERTEX_SEMANTIC_CUSTOM: u32 = 5;

    /// `W3DVertexFormat`: `f32`.
    W3D_VERTEX_FORMAT_FLOAT32: u32 = 0;
    /// `W3DVertexFormat`: two `f32`.
    W3D_VERTEX_FORMAT_FLOAT32X2: u32 = 1;
    /// `W3DVertexFormat`: three `f32`.
    W3D_VERTEX_FORMAT_FLOAT32X3: u32 = 2;
    /// `W3DVertexFormat`: four `f32`.
    W3D_VERTEX_FORMAT_FLOAT32X4: u32 = 3;
    /// `W3DVertexFormat`: four `u8`.
    W3D_VERTEX_FORMAT_UINT8X4: u32 = 4;
    /// `W3DVertexFormat`: four normalised `u8`.
    W3D_VERTEX_FORMAT_UNORM8X4: u32 = 5;
    /// `W3DVertexFormat`: four normalised `i8`.
    W3D_VERTEX_FORMAT_SNORM8X4: u32 = 6;
    /// `W3DVertexFormat`: two `u16`.
    W3D_VERTEX_FORMAT_UINT16X2: u32 = 7;
    /// `W3DVertexFormat`: four `u16`.
    W3D_VERTEX_FORMAT_UINT16X4: u32 = 8;
    /// `W3DVertexFormat`: two normalised `u16`.
    W3D_VERTEX_FORMAT_UNORM16X2: u32 = 9;
    /// `W3DVertexFormat`: four normalised `u16`.
    W3D_VERTEX_FORMAT_UNORM16X4: u32 = 10;
    /// `W3DVertexFormat`: two `i16`.
    W3D_VERTEX_FORMAT_SINT16X2: u32 = 11;
    /// `W3DVertexFormat`: four `i16`.
    W3D_VERTEX_FORMAT_SINT16X4: u32 = 12;
    /// `W3DVertexFormat`: `u32`.
    W3D_VERTEX_FORMAT_UINT32: u32 = 13;
    /// `W3DVertexFormat`: two `u32`.
    W3D_VERTEX_FORMAT_UINT32X2: u32 = 14;
    /// `W3DVertexFormat`: three `u32`.
    W3D_VERTEX_FORMAT_UINT32X3: u32 = 15;
    /// `W3DVertexFormat`: four `u32`.
    W3D_VERTEX_FORMAT_UINT32X4: u32 = 16;
    /// `W3DVertexFormat`: `i32`.
    W3D_VERTEX_FORMAT_SINT32: u32 = 17;
    /// `W3DVertexFormat`: two `i32`.
    W3D_VERTEX_FORMAT_SINT32X2: u32 = 18;
    /// `W3DVertexFormat`: three `i32`.
    W3D_VERTEX_FORMAT_SINT32X3: u32 = 19;
    /// `W3DVertexFormat`: four `i32`.
    W3D_VERTEX_FORMAT_SINT32X4: u32 = 20;
    /// `W3DVertexFormat`: two `f16`.
    W3D_VERTEX_FORMAT_FLOAT16X2: u32 = 21;
    /// `W3DVertexFormat`: four `f16`.
    W3D_VERTEX_FORMAT_FLOAT16X4: u32 = 22;

    /// `W3DIndexFormat`: not indexed.
    W3D_INDEX_FORMAT_NONE: u32 = 0;
    /// `W3DIndexFormat`: `u16` indices.
    W3D_INDEX_FORMAT_UINT16: u32 = 1;
    /// `W3DIndexFormat`: `u32` indices.
    W3D_INDEX_FORMAT_UINT32: u32 = 2;

    /// `W3DTopology`: points.
    W3D_TOPOLOGY_POINT_LIST: u32 = 0;
    /// `W3DTopology`: separate lines.
    W3D_TOPOLOGY_LINE_LIST: u32 = 1;
    /// `W3DTopology`: a line strip.
    W3D_TOPOLOGY_LINE_STRIP: u32 = 2;
    /// `W3DTopology`: separate triangles.
    W3D_TOPOLOGY_TRIANGLE_LIST: u32 = 3;
    /// `W3DTopology`: a triangle strip.
    W3D_TOPOLOGY_TRIANGLE_STRIP: u32 = 4;

    /// `W3DMeshUsage`: never updated.
    W3D_MESH_USAGE_STATIC: u32 = 0;
    /// `W3DMeshUsage`: vertices updated with `w3d_mesh_update_vertices`.
    W3D_MESH_USAGE_DYNAMIC: u32 = 1;

    /// `W3DPrimitive`: a unit triangle.
    W3D_PRIMITIVE_TRIANGLE: u32 = 0;
    /// `W3DPrimitive`: a quad (width, height).
    W3D_PRIMITIVE_QUAD: u32 = 1;
    /// `W3DPrimitive`: a plane (width, depth, subdivisions).
    W3D_PRIMITIVE_PLANE: u32 = 2;
    /// `W3DPrimitive`: a box (width, height, depth).
    W3D_PRIMITIVE_CUBOID: u32 = 3;
    /// `W3DPrimitive`: a UV sphere (radius, segments, rings).
    W3D_PRIMITIVE_SPHERE: u32 = 4;
    /// `W3DPrimitive`: a capped cylinder (radius, height, segments).
    W3D_PRIMITIVE_CYLINDER: u32 = 5;
    /// `W3DPrimitive`: a torus (major radius, minor radius, major and minor segments).
    W3D_PRIMITIVE_TORUS: u32 = 6;

    /// `W3DFilter`: linear.
    W3D_FILTER_LINEAR: u32 = 0;
    /// `W3DFilter`: nearest.
    W3D_FILTER_NEAREST: u32 = 1;

    /// `W3DAddressMode`: repeat.
    W3D_ADDRESS_MODE_REPEAT: u32 = 0;
    /// `W3DAddressMode`: clamp to the edge.
    W3D_ADDRESS_MODE_CLAMP_TO_EDGE: u32 = 1;
    /// `W3DAddressMode`: mirrored repeat.
    W3D_ADDRESS_MODE_MIRROR_REPEAT: u32 = 2;

    /// `W3DMaterialKind`: the built-in unlit shader.
    W3D_MATERIAL_KIND_UNLIT: u32 = 0;
    /// `W3DMaterialKind`: the built-in lit shader.
    W3D_MATERIAL_KIND_LIT: u32 = 1;
    /// `W3DMaterialKind`: a shader of `w3d_shader_create`.
    W3D_MATERIAL_KIND_CUSTOM: u32 = 2;

    /// `W3DBlendMode`: opaque.
    W3D_BLEND_MODE_OPAQUE: u32 = 0;
    /// `W3DBlendMode`: alpha blending.
    W3D_BLEND_MODE_ALPHA: u32 = 1;
    /// `W3DBlendMode`: premultiplied alpha.
    W3D_BLEND_MODE_PREMULTIPLIED: u32 = 2;
    /// `W3DBlendMode`: additive.
    W3D_BLEND_MODE_ADDITIVE: u32 = 3;
    /// `W3DBlendMode`: no fixed-function blending; the shader blends (experimental).
    W3D_BLEND_MODE_PROGRAMMABLE: u32 = 4;

    /// `W3DCullMode`: back faces culled.
    W3D_CULL_MODE_BACK: u32 = 0;
    /// `W3DCullMode`: nothing culled.
    W3D_CULL_MODE_NONE: u32 = 1;
    /// `W3DCullMode`: front faces culled.
    W3D_CULL_MODE_FRONT: u32 = 2;

    /// `W3DNativeStage`: before the main pass.
    W3D_NATIVE_STAGE_BEFORE_MAIN_PASS: u32 = 1;
    /// `W3DNativeStage`: after the main pass and its MSAA resolve.
    W3D_NATIVE_STAGE_AFTER_MAIN_PASS: u32 = 2;
    /// `W3DNativeStage`: at the end of the frame.
    W3D_NATIVE_STAGE_AFTER_FRAME: u32 = 4;

    /// `W3DRenderFeature`: the depth prepass.
    W3D_RENDER_FEATURE_DEPTH_PREPASS: u32 = 1;
    /// `W3DRenderFeature`: two-phase GPU occlusion culling.
    W3D_RENDER_FEATURE_OCCLUSION_CULLING: u32 = 2;
    /// `W3DRenderFeature`: tiled lighting (up to 256 local lights).
    W3D_RENDER_FEATURE_TILED_LIGHTING: u32 = 4;
    /// `W3DRenderFeature`: order-independent transparency (experimental, Apple GPUs).
    W3D_RENDER_FEATURE_ORDER_INDEPENDENT_TRANSPARENCY: u32 = 8;

    /// `W3DCapability`: this build installs native Metal hooks (`w3d_engine_set_native_hooks`).
    W3D_CAPABILITY_NATIVE_METAL: u32 = 1;
    /// `W3DCapability`: this build registers shaders with an MSL fragment stage
    /// (`w3d_shader_create_with_msl_fragment`).
    W3D_CAPABILITY_MSL_FRAGMENT: u32 = 2;
    /// `W3DCapability`: this build has order-independent transparency
    /// (`W3D_RENDER_FEATURE_ORDER_INDEPENDENT_TRANSPARENCY`).
    W3D_CAPABILITY_ORDER_INDEPENDENT_TRANSPARENCY: u32 = 4;

    /// `W3DLightKind`: a point light, shining in every direction.
    W3D_LIGHT_KIND_POINT: u32 = 0;
    /// `W3DLightKind`: a spot light, shining in a cone.
    W3D_LIGHT_KIND_SPOT: u32 = 1;

    /// `W3DFeatureStatus`: not requested, not in effect.
    W3D_FEATURE_STATUS_OFF: u32 = 0;
    /// `W3DFeatureStatus`: requested and in effect.
    W3D_FEATURE_STATUS_ON: u32 = 1;
    /// `W3DFeatureStatus`: not requested, in effect because another feature in effect needs it.
    W3D_FEATURE_STATUS_IMPLIED: u32 = 2;
    /// `W3DFeatureStatus`: requested; this build does not include it.
    W3D_FEATURE_STATUS_UNSUPPORTED_BUILD: u32 = 3;
    /// `W3DFeatureStatus`: requested; the device cannot run it.
    W3D_FEATURE_STATUS_UNSUPPORTED_DEVICE: u32 = 4;
    /// `W3DFeatureStatus`: requested; the engine has no depth buffer.
    W3D_FEATURE_STATUS_NO_DEPTH_BUFFER: u32 = 5;
    /// `W3DFeatureStatus`: requested; frame hooks with an intermediate format own the output.
    W3D_FEATURE_STATUS_OVERRIDDEN: u32 = 6;
    /// `W3DFeatureStatus`: requested; a feature it needs is not in effect.
    W3D_FEATURE_STATUS_MISSING_PREREQUISITE: u32 = 7;
}

/// Process-wide host settings.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct W3DHostConfig {
    /// How long the application must stay active before rendering resumes. 0 = 50 ms.
    /// The first activation of the process skips this wait.
    pub settle_ns: u64,
    /// A `W3DRenderMode`. 0 = continuous.
    pub render_mode: u32,
    /// Bytes of per-draw immediate data (`var<immediate>`) the device enables: 0 (off) or a
    /// multiple of 4 up to 256.
    pub immediate_size: u32,
}

/// Engine settings.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct W3DEngineConfig {
    /// MSAA sample count: 1, 2, 4 or 8. 0 = 4.
    pub sample_count: u32,
    /// C `bool`: disable the depth buffer.
    pub no_depth: u8,
    /// C `bool`: free mesh and texture bytes after their first upload.
    pub release_cpu_copies: u8,
    /// Target for applying queued payloads each frame, in units of 16 MiB. 0 disables it.
    pub upload_budget_16mib: u8,
    /// Set to zero.
    pub reserved: [u8; 1],
}

/// The view that hosts the layer, at this tick. Sizes are pixels.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct W3DViewState {
    /// Width in pixels.
    pub width_px: u32,
    /// Height in pixels.
    pub height_px: u32,
    /// Pixels per point.
    pub scale: f32,
    /// C `bool`: the view is in a window.
    pub in_window: u8,
    /// C `bool`: the view, or an ancestor, is hidden.
    pub hidden: u8,
    /// Ignored.
    pub reserved: [u8; 2],
}

/// Result of `w3d_engine_tick`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct W3DTick {
    /// The surface this tick opened, or 0.
    pub opened: W3DSurface,
    /// The current surface of this engine, or 0.
    pub surface: W3DSurface,
    /// A `W3DSurfaceState`.
    pub state: u32,
    /// A `W3DHalt`.
    pub halt: u32,
    /// A `W3DRefusal`.
    pub refusal: u32,
    /// Keep the display link running.
    pub wants_tick: bool,
    /// Zero.
    pub reserved: [u8; 3],
}

/// Host status. The startup fields measure elapsed time from the first successful host
/// configuration and keep the first value for the lifetime of the process. Values are whole
/// milliseconds rounded down and clamped to 1..65535. A field is 0 until its milestone is
/// reported.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct W3DHostStatus {
    /// The current surface, or 0.
    pub surface: W3DSurface,
    /// Frames presented by the current surface.
    pub presented: u64,
    /// Host clock time of the last present, or 0.
    pub last_present_ns: u64,
    /// A `W3DSurfaceState`.
    pub state: u32,
    /// A `W3DHalt`.
    pub halt: u32,
    /// GPU submission is currently admitted.
    pub live: bool,
    /// The layer gave no drawable several times in a row; the host retries once a second.
    pub drawable_unavailable: bool,
    /// First tick that opened an epoch for a view.
    pub startup_opened_ms: u16,
    /// First successful rendering device open.
    pub startup_device_ms: u16,
    /// First frame present reported by the host.
    pub startup_presented_ms: u16,
}

/// Lifecycle counters. See the header for each field.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct W3DDiagnostics {
    /// Devices opened.
    pub devices: u64,
    /// Command buffers created.
    pub buffers_created: u64,
    /// Command buffers committed.
    pub buffers_committed: u64,
    /// Finished command buffers whose scheduled handler ran.
    pub buffers_scheduled: u64,
    /// Command buffers finished without error.
    pub buffers_completed: u64,
    /// Command buffers finished with an error.
    pub buffers_errored: u64,
    /// Commits after submission was closed. Must stay 0.
    pub commits_after_close: u64,
    /// Commits outside an admitted section. Must stay 0.
    pub commits_outside_sections: u64,
    /// Command buffers created after submission was closed.
    pub created_after_close: u64,
    /// Frames encoded and dropped uncommitted.
    pub frames_dropped: u64,
    /// Command buffers created without a record. Must stay 0.
    pub unseen: u64,
    /// Queue messages forwarded without a record. Must stay 0.
    pub forwarded: u64,
    /// Handlers that showed a buffer let go as uncommitted was committed after all.
    pub handlers_after_let_go: u64,
    /// Completed handlers that failed.
    pub handler_failures: u64,
    /// Admissions refused.
    pub admissions_refused: u64,
    /// Device losses.
    pub device_losses: u64,
    /// Surfaces dropped.
    pub surfaces_dropped: u64,
    /// Of those, the ones whose GPU work ended with an error.
    pub surfaces_dropped_with_error: u64,
    /// Surfaces kept for the rest of the process.
    pub surfaces_retained: u64,
    /// Epochs closed out.
    pub epochs_closed_out: u64,
    /// The last acknowledged epoch.
    pub acknowledged_epoch: u64,
    /// The last closed-out epoch.
    pub closed_out_epoch: u64,
    /// The most recently closed epoch, or 0.
    pub last_epoch: u64,
    /// When it was closed.
    pub last_closed_at_ns: u64,
    /// The first background entry after its close.
    pub last_background_at_ns: u64,
    /// When the render thread acknowledged it.
    pub last_acknowledged_at_ns: u64,
    /// When it was closed out.
    pub last_closed_out_at_ns: u64,
    /// Command buffers in flight at its close.
    pub last_in_flight_at_close: u64,
    /// Command buffers committed in it.
    pub last_committed: u64,
    /// Of those, after the close. Must be 0.
    pub last_committed_after_close: u64,
    /// Of those that finished, the ones observed scheduled.
    pub last_scheduled: u64,
    /// Of those, the ones that finished.
    pub last_finished: u64,
    /// Of those, the ones with an error.
    pub last_errored: u64,
    /// When its last commit was seen.
    pub last_commit_ns: u64,
    /// Its latest scheduled-handler time.
    pub last_scheduled_ns: u64,
    /// Its latest completed-handler time.
    pub last_finished_ns: u64,
    /// When all of its work had finished.
    pub last_all_finished_at_ns: u64,
    /// A `W3DHalt`.
    pub halt: u32,
    /// 0 before the first close; 1 resign, 2 background, 3 detach.
    pub last_close_reason: u32,
    /// Records held by the observer.
    pub records_listed: u32,
    /// 0, or the code of the missing evidence (see [`crate::missing_reason_code`]).
    pub missing_reason: u32,
    /// Frames in flight.
    pub frames_in_flight: u32,
    /// A buffer of the last closed epoch was scheduled after the background was entered.
    pub last_scheduled_after_background: bool,
    /// A buffer of the last closed epoch finished after the background was entered.
    pub last_finished_after_background: bool,
    /// Zero.
    pub reserved: [u8; 2],
}

/// Per-engine counters.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct W3DEngineStats {
    /// Frames encoded.
    pub frames_encoded: u64,
    /// Encoded frames dropped.
    pub frames_dropped: u64,
    /// Scene commands applied.
    pub commands_applied: u64,
    /// Render-thread errors queued.
    pub errors_queued: u64,
    /// Bytes written to the GPU.
    pub upload_bytes_total: u64,
    /// Draw calls of the last frame.
    pub draw_calls: u32,
    /// Instances of the last frame.
    pub instances: u32,
    /// Triangles of the last frame (saturated).
    pub triangles: u32,
    /// Nodes drawn by the last frame.
    pub nodes_drawn: u32,
    /// MSAA sample count in use.
    pub sample_count: u32,
    /// Zero.
    pub reserved: u32,
}

/// Optional pass counters of the most recent frame and the host's frame timings.
/// Timings are over the last 128 presented frames in the process, reported for the engine
/// that owns the current surface. Each timing is zero until sampled and for other engines.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct W3DRenderStats {
    /// Draw calls of the depth prepass.
    pub prepass_draw_calls: u32,
    /// Ambient occlusion passes (2 with ambient occlusion, otherwise 0).
    pub ambient_occlusion_passes: u32,
    /// Nodes drawn with a coarser level of detail.
    pub nodes_lod_reduced: u32,
    /// Nodes hidden beyond their cull distance.
    pub nodes_lod_culled: u32,
    /// Draws whose instances occlusion culling tested on the GPU.
    pub occlusion_culled_draws: u32,
    /// Instances of those draws.
    pub occlusion_tested_instances: u32,
    /// Local lights shaded with.
    pub local_lights: u32,
    /// Columns of the light grid the frame culled its local lights with
    /// (64 × 64), or 0 when it shaded every local light at every fragment.
    pub light_tiles: u32,
    /// Draw calls that added to the order-independent transparency sums.
    pub transparency_draw_calls: u32,
    /// Median render-thread time (encode, uploads, submit and present), in microseconds.
    pub frame_cpu_p50_us: u32,
    /// 95th percentile of the render-thread time, in microseconds.
    pub frame_cpu_p95_us: u32,
    /// Median GPU time, in microseconds.
    pub frame_gpu_p50_us: u32,
    /// 95th percentile of the GPU time, in microseconds.
    pub frame_gpu_p95_us: u32,
    /// Largest upload in one frame, in whole KiB, saturating at `u32::MAX`.
    pub upload_peak_kib: u32,
    /// Pending upload data kept from dropped frames, in whole KiB, saturating at `u32::MAX`.
    pub deferred_kib: u32,
    /// Peak pending upload data kept from dropped frames, in whole KiB, saturating at `u32::MAX`.
    pub deferred_peak_kib: u32,
}

/// Requested and effective render features of an engine.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct W3DRenderFeatureReport {
    /// `frames_encoded` of the engine when the report was read; 0 while no frame is reported.
    pub frame: u64,
    /// The `W3DRenderFeature` mask last set (the UI thread's view).
    pub requested: u32,
    /// The mask the reported frame was encoded with.
    pub resolved: u32,
    /// The mask in effect in that frame (on or implied).
    pub effective: u32,
    /// 1 while the latest request has not been through a frame.
    pub pending: u32,
    /// `W3DFeatureStatus` per `W3DRenderFeature` bit index (0..3); the others 0.
    pub status: [u32; 8],
    /// The MSAA sample count requested.
    pub requested_sample_count: u32,
    /// The MSAA sample count of the reported frame; 0 while no frame is reported.
    pub sample_count: u32,
    /// `W3DFeatureStatus` of the scene's ambient occlusion.
    pub ambient_occlusion: u32,
    /// `W3DFeatureStatus` of the scene's bloom.
    pub bloom: u32,
    /// `W3DFeatureStatus` of tone mapping.
    pub tone_mapping: u32,
    /// Zero.
    pub reserved: [u32; 7],
}

/// Timed owner tick. Clock offsets are relative to the paired app clock sample.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct W3DCadenceTick {
    /// Size in bytes of this structure.
    pub size: u32,
    /// W3D_MOBILE_STRUCT_VERSION.
    pub version: u32,
    /// A W3D_CADENCE_PROFILE_* value.
    pub profile: u32,
    /// A W3D_CADENCE_ADAPTATION_* value.
    pub adaptation: u32,
    /// 0 or 1.
    pub low_power: u32,
    /// A W3D_CADENCE_THERMAL_* value.
    pub thermal: u32,
    /// Paired host uptime sampled with w3d_host_now_ns.
    pub host_sample_ns: u64,
    /// Display link timestamp minus the paired application clock sample.
    pub timestamp_offset_ns: i64,
    /// Display link target minus the paired application clock sample.
    pub target_offset_ns: i64,
    /// Display link period in nanoseconds.
    pub period_ns: u64,
    /// Zero.
    pub reserved: u64,
}

/// Process-scope pacing observations. The counts can advance independently.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct W3DCadenceStatus {
    /// Size in bytes of this structure.
    pub size: u32,
    /// W3D_MOBILE_STRUCT_VERSION.
    pub version: u32,
    /// W3D_CADENCE_REPORT_* availability bits.
    pub flags: u32,
    /// A W3D_CADENCE_PROFILE_* value.
    pub requested_profile: u32,
    /// The effective W3D_CADENCE_PROFILE_* value.
    pub effective_profile: u32,
    /// A W3D_CADENCE_ADAPTATION_* value.
    pub adaptation: u32,
    /// A W3D_CADENCE_REASON_* value.
    pub reason: u32,
    /// A W3D_CADENCE_THERMAL_* value.
    pub thermal: u32,
    /// 0 or 1.
    pub low_power: u32,
    /// Effective requested frame rate, or zero in on-demand mode.
    pub target_fps: u32,
    /// Owner surface generation, or zero.
    pub surface: u64,
    /// Timed ticks from a live owner.
    pub timed_ticks: u64,
    /// Non-replaceable mailbox requests.
    pub mandatory_requests: u64,
    /// Replaceable timed frames published.
    pub cadence_requests: u64,
    /// Requests with deadlines that had passed.
    pub late: u64,
    /// Duplicate or unclaimed requests coalesced.
    pub coalesced: u64,
    /// Selected requests replaced before encoding.
    pub superseded: u64,
    /// Ticks decimated to fit the effective rate.
    pub rate_limited: u64,
    /// Invalid or stale clock inputs.
    pub invalid_timing: u64,
    /// Timed requests blocked by in-flight limits.
    pub lead_blocked: u64,
    /// Frame sections admitted by the host gate.
    pub admitted: u64,
    /// Native frame submits with positive evidence.
    pub submitted: u64,
    /// Observed command-buffer commits in frame sections.
    pub observed_frame_commits: u64,
    /// Submitted frame sections with all observed work finished.
    pub completed: u64,
    /// Present API calls.
    pub present_calls: u64,
    /// Actual display count, valid only with its availability bit.
    pub actual_presentation: u64,
    /// Zero.
    pub reserved: u64,
}

/// Revisioned rendering request. Omitted budget fields must be zero.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct W3DRendererProfile {
    /// Size in bytes of this structure.
    pub size: u32,
    /// W3D_MOBILE_STRUCT_VERSION.
    pub version: u32,
    /// Requested MSAA count of 1, 2, 4, 8 or 16.
    pub sample_count: u32,
    /// A W3D_PROFILE_DEPTH_* value.
    pub depth_format: u32,
    /// W3D_RENDER_FEATURE_* and W3D_PROFILE_FRUSTUM_CULLING bits.
    pub render_flags: u32,
    /// A W3D_PROFILE_TONE_* value.
    pub tone_mapping: u32,
    /// A W3D_PROFILE_LIGHTING_* value.
    pub forward_lighting: u32,
    /// Directional shadow map size, or zero to turn it off.
    pub shadow_map_size: u32,
    /// Local shadow map size, or zero to turn it off.
    pub local_shadow_map_size: u32,
    /// Directional cascades, 1 to 4.
    pub shadow_cascades: u32,
    /// Positive directional shadow distance.
    pub shadow_distance: f32,
    /// Cascade split parameter in [0, 1].
    pub shadow_split_lambda: f32,
    /// Cascade blend fraction in [0, 0.5].
    pub shadow_cascade_blend: f32,
    /// Non-negative depth bias in texels.
    pub shadow_depth_bias: f32,
    /// Non-negative normal bias in texels.
    pub shadow_normal_bias: f32,
    /// W3D_PROFILE_BUDGET_* bits for supplied limits.
    pub budget_flags: u32,
    /// W3D_PROFILE_STREAM_* bits for supplied limits.
    pub streaming_flags: u32,
    /// Zero.
    pub reserved: u32,
    /// Logical scene payload and arena cap.
    pub scene_cpu_bytes: u64,
    /// New ordinary per-frame upload cap.
    pub ordinary_upload_bytes_per_frame: u64,
    /// New stream staging cap per frame.
    pub stream_upload_bytes_per_frame: u64,
    /// Logical ordinary GPU cap. The current Apple painter refuses it.
    pub renderer_gpu_bytes: u64,
    /// Maximum material pipeline entries.
    pub material_pipelines: u64,
    /// Idle upload arena cap.
    pub idle_upload_bytes: u64,
    /// Target unpinned stream residency at pressure.
    pub pressure_stream_gpu_bytes: u64,
    /// Positive target in logical queued upload bytes per frame.
    pub upload_budget: u64,
    /// Maximum kept dropped-frame upload bytes with retained CPU copies.
    pub deferred_limit: u64,
}

/// Device-scoped facts from a current renderer profile observation.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct W3DRendererCapabilities {
    /// Size in bytes of this structure.
    pub size: u32,
    /// W3D_MOBILE_STRUCT_VERSION.
    pub version: u32,
    /// 1 if a current device observation is available.
    pub available: u32,
    /// W3D_PROFILE_DEVICE_* device or host capability bits.
    pub device_flags: u32,
    /// Maximum 2D texture side, in pixels.
    pub max_texture_dimension_2d: u32,
    /// Zero.
    pub reserved: u32,
    /// Maximum storage buffer binding size, in bytes.
    pub max_storage_buffer_binding_size: u64,
}

/// Shadow evidence for a profile frame.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct W3DProfileShadowReport {
    /// Configured map extent.
    pub requested_size: u32,
    /// Recorded map extent, zero without shadow draws.
    pub recorded_size: u32,
    /// Number of shadow casters counted.
    pub casters: u32,
    /// Recorded shadow draw calls.
    pub draw_calls: u32,
    /// A W3D_PROFILE_SHADOW_* value.
    pub state: u32,
    /// Zero.
    pub reserved: u32,
}

/// Local lighting route actually recorded.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct W3DProfileLightingReport {
    /// A W3D_PROFILE_LIGHTING_* value.
    pub requested: u32,
    /// A W3D_PROFILE_LIGHTING_* value.
    pub effective: u32,
    /// A W3D_PROFILE_LIGHTING_FALLBACK_* value.
    pub fallback: u32,
    /// Registered local lights.
    pub input_lights: u32,
    /// Local lights selected for shading.
    pub selected_lights: u32,
    /// Local lights excluded by the selection cap.
    pub excluded_by_cap: u32,
    /// Local lights rejected by camera selection.
    pub frustum_culled: u32,
    /// View grid cells.
    pub view_cells: u32,
    /// Candidate light memberships in the grid.
    pub view_memberships: u32,
    /// Recorded compute dispatches.
    pub view_dispatches: u32,
    /// 1 if the view grid bounds were rebuilt.
    pub view_bounds_rebuilt: u32,
    /// Zero.
    pub reserved: u32,
    /// Logical size of the view mask.
    pub view_mask_bytes: u64,
    /// View mask and bounds staged bytes.
    pub view_upload_bytes: u64,
}

/// Revision-matched profile status. Apple frames are reported through upload admission.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct W3DRenderDiagnostics {
    /// Size in bytes of this structure.
    pub size: u32,
    /// W3D_MOBILE_STRUCT_VERSION.
    pub version: u32,
    /// W3D_PROFILE_REPORT_* availability and pending bits.
    pub flags: u32,
    /// A W3D_PROFILE_REFUSAL_* value.
    pub refusal: u32,
    /// A W3D_PROFILE_FRAME_* value.
    pub frame_stage: u32,
    /// Reported frame width in pixels.
    pub width: u32,
    /// Reported frame height in pixels.
    pub height: u32,
    /// MSAA actually recorded.
    pub sample_count: u32,
    /// MSAA configured in the renderer.
    pub configured_sample_count: u32,
    /// A W3D_PROFILE_DEPTH_* value.
    pub configured_depth_format: u32,
    /// Renderer features and frustum culling configuration.
    pub configured_render_flags: u32,
    /// A W3D_PROFILE_TONE_* value.
    pub configured_tone_mapping: u32,
    /// Feature mask requested when the frame was encoded.
    pub resolved_features: u32,
    /// Feature mask effective in the frame.
    pub effective_features: u32,
    /// W3DFeatureStatus by W3DRenderFeature bit index.
    pub feature_status: [u32; 4],
    /// The frame's W3DFeatureStatus for ambient occlusion.
    pub ambient_occlusion: u32,
    /// The frame's W3DFeatureStatus for bloom.
    pub bloom: u32,
    /// The frame's W3DFeatureStatus for tone mapping.
    pub tone_mapping: u32,
    /// The W3D_PROFILE_LIMIT_* admission failure kind.
    pub budget_limit: u32,
    /// Zero.
    pub reserved: u32,
    /// Latest submitted profile revision, or zero.
    pub requested_revision: u64,
    /// Latest applied revision, or zero.
    pub applied_revision: u64,
    /// Scene revision of the matching frame.
    pub scene_revision: u64,
    /// Renderer generation of the matching frame.
    pub device_generation: u64,
    /// Reported hard budget cap when available.
    pub budget_cap: u64,
    /// Reported prospective requirement when available.
    pub budget_required: u64,
    /// Valid only with actual presentation evidence.
    pub actual_presentation_ns: u64,
    /// Latest profile request.
    pub requested: W3DRendererProfile,
    /// Directional shadow then local shadow.
    pub shadows: [W3DProfileShadowReport; 2],
    /// Recorded local light selection and fallback.
    pub lighting: W3DProfileLightingReport,
}

/// Optional post-processing controls paired with one renderer profile request.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct W3DPostSettings {
    /// Input size in bytes.
    pub size: u32,
    /// W3D_MOBILE_STRUCT_VERSION.
    pub version: u32,
    /// W3D_POST_SETTINGS_BLOOM if bloom parameters are present.
    pub flags: u32,
    /// W3D_POST_SSAO_* estimator resolution.
    pub ssao_resolution: u32,
    /// Maximum bloom levels in 1..=7.
    pub bloom_max_levels: u32,
    /// Finite nonnegative linear exposure. 1 is neutral.
    pub exposure: f32,
    /// Finite nonnegative bloom intensity.
    pub bloom_intensity: f32,
    /// Finite nonnegative threshold.
    pub bloom_threshold: f32,
    /// Finite nonnegative soft knee.
    pub bloom_knee: f32,
    /// Blur radius scale in 0.25..=4.
    pub bloom_radius: f32,
    /// Zero.
    pub reserved: u32,
}

/// One revision-matched profile and recorded post-processing snapshot.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct W3DPostDiagnostics {
    /// Output size in bytes.
    pub size: u32,
    /// W3D_MOBILE_STRUCT_VERSION.
    pub version: u32,
    /// W3D_POST_REPORT_* presence bits.
    pub flags: u32,
    /// Zero.
    pub reserved: u32,
    /// Matching profile from the same snapshot.
    pub profile: W3DRenderDiagnostics,
    /// Explicit request, if present.
    pub requested_post: W3DPostSettings,
    /// Exposure configured when the matching frame was encoded.
    pub configured_exposure: f32,
    /// Recorded W3D_POST_SSAO_* estimator, with W3D_POST_REPORT_AO.
    pub ao_resolution: u32,
    /// Full-resolution prepass depth extent, with W3D_POST_REPORT_AO.
    pub ao_depth_extent: [u32; 2],
    /// Raw estimator extent, with W3D_POST_REPORT_AO.
    pub ao_raw_extent: [u32; 2],
    /// Resolved visibility extent, with W3D_POST_REPORT_AO.
    pub ao_output_extent: [u32; 2],
    /// Bloom first mip extent, with W3D_POST_REPORT_BLOOM.
    pub bloom_base_extent: [u32; 2],
    /// Recorded mips, with W3D_POST_REPORT_BLOOM.
    pub bloom_levels: u32,
}

/// A built-in metallic-roughness material. Base colour and emissive are linear.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct W3DPbrMaterialDesc {
    /// Size in bytes of this structure.
    pub size: u32,
    /// W3D_MOBILE_STRUCT_VERSION.
    pub version: u32,
    /// A W3DBlendMode other than programmable.
    pub blend: u32,
    /// A W3DCullMode.
    pub cull: u32,
    /// W3D_TYPED_MATERIAL_* flags.
    pub flags: u32,
    /// Zero.
    pub reserved: u32,
    /// Linear RGBA base colour.
    pub base_color: [f32; 4],
    /// Linear RGB emission.
    pub emissive: [f32; 3],
    /// Metallic factor in [0, 1].
    pub metallic: f32,
    /// Perceptual roughness in [0, 1].
    pub roughness: f32,
    /// Finite normal-map scale.
    pub normal_scale: f32,
    /// Occlusion strength in [0, 1].
    pub occlusion_strength: f32,
    /// Cutoff in (0, 1] for an opaque alpha mask, otherwise zero.
    pub alpha_cutoff: f32,
    /// Optional base, metallic-roughness, normal and occlusion texture IDs. Zero means absent.
    pub textures: [W3DTexture; 4],
    /// Zero.
    pub reserved_tail: [u64; 2],
}

/// An opaque built-in lit material with alpha testing.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct W3DMaskMaterialDesc {
    /// Size in bytes of this structure.
    pub size: u32,
    /// W3D_MOBILE_STRUCT_VERSION.
    pub version: u32,
    /// A W3DCullMode.
    pub cull: u32,
    /// W3D_TYPED_MATERIAL_NO_DEPTH_TEST or W3D_TYPED_MATERIAL_NO_DEPTH_WRITE.
    pub flags: u32,
    /// Linear RGBA base colour.
    pub base_color: [f32; 4],
    /// Cutoff in (0, 1].
    pub alpha_cutoff: f32,
    /// Zero.
    pub reserved: u32,
    /// Base colour texture ID, or zero.
    pub texture: W3DTexture,
}

/// One attribute of a vertex layout.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct W3DVertexAttribute {
    /// A `W3DVertexSemantic`.
    pub semantic: u32,
    /// Set index for texture coordinates and colours; the application's id for custom data.
    pub semantic_index: u32,
    /// A `W3DVertexFormat`.
    pub format: u32,
    /// Byte offset inside one vertex.
    pub offset: u32,
    /// `@location` in the vertex shader.
    pub shader_location: u32,
}

/// Interleaved geometry with an arbitrary vertex layout.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct W3DMeshDesc {
    /// The vertex bytes.
    pub vertices: *const c_void,
    /// Size of `vertices` in bytes.
    pub vertex_bytes: usize,
    /// Bytes per vertex.
    pub vertex_stride: u32,
    /// Number of `attributes`.
    pub attribute_count: u32,
    /// The attributes.
    pub attributes: *const W3DVertexAttribute,
    /// The indices, or null.
    pub indices: *const c_void,
    /// Number of indices.
    pub index_count: u32,
    /// A `W3DIndexFormat`.
    pub index_format: u32,
    /// A `W3DTopology`.
    pub topology: u32,
    /// A `W3DMeshUsage`.
    pub usage: u32,
}

/// A vertex of the standard layout.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct W3DStandardVertex {
    /// Position.
    pub position: [f32; 3],
    /// Unit normal.
    pub normal: [f32; 3],
    /// Texture coordinates.
    pub uv: [f32; 2],
    /// Linear RGBA.
    pub color: [f32; 4],
}

/// An RGBA8 image.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct W3DTextureDesc {
    /// `width * height * 4` bytes, rows top to bottom.
    pub pixels: *const u8,
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// C `bool`: the bytes are sRGB-encoded.
    pub srgb: u8,
    /// C `bool`: generate a full mip chain.
    pub mipmaps: u8,
    /// Ignored.
    pub reserved: [u8; 2],
    /// A `W3DFilter`.
    pub filter: u32,
    /// A `W3DAddressMode`.
    pub address_mode: u32,
}

/// A material.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct W3DMaterialDesc {
    /// A `W3DMaterialKind`.
    pub kind: u32,
    /// A `W3DBlendMode`.
    pub blend: u32,
    /// A `W3DCullMode`.
    pub cull: u32,
    /// Entries of `buffers` in use.
    pub buffer_count: u32,
    /// Custom materials only.
    pub shader: W3DShader,
    /// Built-in materials: linear RGBA base colour.
    pub base_color: [f32; 4],
    /// Texture slots; 0 = none.
    pub textures: [W3DTexture; 4],
    /// Application storage buffers.
    pub buffers: [W3DBuffer; 4],
    /// Custom materials: the uniform block.
    pub params: *const c_void,
    /// Its size in bytes.
    pub params_len: usize,
    /// C `bool`: no depth test.
    pub disable_depth_test: u8,
    /// C `bool`: no depth writes.
    pub disable_depth_write: u8,
    /// Ignored.
    pub reserved: [u8; 6],
}

/// The Metal device, as native hooks are told of it (experimental). Filled in by the library.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct W3DNativeDeviceInfo {
    /// `id<MTLDevice>`, borrowed for the call.
    pub device: *mut c_void,
    /// The `MTLPixelFormat` of the scene colour texture.
    pub scene_color_format: u64,
    /// The `MTLPixelFormat` of the output texture.
    pub output_format: u64,
    /// The highest `MTLGPUFamilyAppleN` supported (0: none).
    pub apple_gpu_family: u32,
    /// Tile shaders and imageblocks are available.
    pub tile_shaders: bool,
    /// The process runs in the iOS simulator.
    pub simulator: bool,
    /// Zero.
    pub reserved: [u8; 2],
}

/// One stage of one frame, as native hooks see it (experimental). Filled in by the library.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct W3DNativeFrameInfo {
    /// A `W3DNativeStage`.
    pub stage: u32,
    /// Output width in pixels.
    pub width: u32,
    /// Output height in pixels.
    pub height: u32,
    /// The scene time, in seconds.
    pub time_seconds: f32,
    /// Frames encoded before this one.
    pub frame_index: u64,
    /// The camera's view matrix, column-major.
    pub view: [f32; 16],
    /// The camera's projection matrix, column-major (depth 0..1).
    pub projection: [f32; 16],
    /// `id<MTLTexture>` the main pass renders into, borrowed for the call.
    pub scene_color: *mut c_void,
    /// `id<MTLTexture>` of the frame's output, borrowed for the call.
    pub output: *mut c_void,
}

/// The stages a native hook encodes this frame: a mask of `W3DNativeStage` values.
pub type W3DNativeStagesFn = Option<unsafe extern "C" fn(context: *mut c_void) -> u32>;
/// A device is ready, or the frame's pixel formats changed.
pub type W3DNativeDeviceReadyFn =
    Option<unsafe extern "C" fn(context: *mut c_void, info: *const W3DNativeDeviceInfo)>;
/// Encodes one stage into `pass`; false drops the frame and removes the hooks.
pub type W3DNativeEncodeFn = Option<
    unsafe extern "C" fn(
        context: *mut c_void,
        frame: *const W3DNativeFrameInfo,
        pass: *mut c_void,
    ) -> bool,
>;
/// A notification with the hooks' context only.
pub type W3DNativeContextFn = Option<unsafe extern "C" fn(context: *mut c_void)>;

/// Native Metal hooks (experimental). Filled in by the caller; copied by the library.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct W3DNativeHooks {
    /// Passed to every function.
    pub context: *mut c_void,
    /// Required.
    pub stages: W3DNativeStagesFn,
    /// May be null.
    pub device_ready: W3DNativeDeviceReadyFn,
    /// May be null.
    pub device_lost: W3DNativeContextFn,
    /// Required.
    pub encode: W3DNativeEncodeFn,
    /// May be null.
    pub frame_dropped: W3DNativeContextFn,
    /// May be null. Called once, after the last other call.
    pub release: W3DNativeContextFn,
}

/// One coarser level of detail of a node.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct W3DLodLevel {
    /// The mesh drawn at this level.
    pub mesh: W3DMesh,
    /// Camera distance, in world units, from which the level is used.
    pub distance: f32,
    /// Ignored.
    pub reserved: u32,
}

/// A local (point or spot) light.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct W3DLightDesc {
    /// A `W3DLightKind`.
    pub kind: u32,
    /// World-space position.
    pub position: [f32; 3],
    /// Linear RGB, not negative.
    pub color: [f32; 3],
    /// Strength at distance 1, not negative.
    pub intensity: f32,
    /// Distance at which the light has faded to zero; positive.
    pub range: f32,
    /// Spot lights: the direction the cone points in, non-zero (normalised by the library).
    pub direction: [f32; 3],
    /// Spot lights: the half-angle in radians inside which the light is at full strength.
    pub inner_angle: f32,
    /// Spot lights: the half-angle in radians outside which the light is dark, up to pi/2.
    pub outer_angle: f32,
    /// Ignored.
    pub reserved: [u32; 4],
}

/// One instance of an instanced node.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct W3DInstance {
    /// Column-major, relative to the node's transform.
    pub transform: [f32; 16],
    /// Linear RGBA multiplier.
    pub tint: [f32; 4],
}

/// Layout of one structure: name, size, alignment, and each field's name and offset.
#[doc(hidden)]
pub type StructLayout = (&'static str, usize, usize, &'static [(&'static str, usize)]);

macro_rules! layouts {
    ($( $name:ident { $($field:ident),* $(,)? } )*) => {
        /// The layout of every structure of the header, for the conformance test.
        #[doc(hidden)]
        pub const ALL_LAYOUTS: &[StructLayout] = &[$(
            (
                stringify!($name),
                std::mem::size_of::<$name>(),
                std::mem::align_of::<$name>(),
                &[$( (stringify!($field), std::mem::offset_of!($name, $field)) ),*],
            )
        ),*];
    };
}

layouts! {
    W3DHostConfig { settle_ns, render_mode, immediate_size }
    W3DEngineConfig { sample_count, no_depth, release_cpu_copies, upload_budget_16mib, reserved }
    W3DViewState { width_px, height_px, scale, in_window, hidden, reserved }
    W3DTick { opened, surface, state, halt, refusal, wants_tick, reserved }
    W3DHostStatus {
        surface, presented, last_present_ns, state, halt, live, drawable_unavailable,
        startup_opened_ms, startup_device_ms, startup_presented_ms,
    }
    W3DDiagnostics {
        devices, buffers_created, buffers_committed, buffers_scheduled, buffers_completed,
        buffers_errored, commits_after_close, commits_outside_sections, created_after_close,
        frames_dropped, unseen, forwarded, handlers_after_let_go, handler_failures,
        admissions_refused, device_losses, surfaces_dropped, surfaces_dropped_with_error,
        surfaces_retained, epochs_closed_out, acknowledged_epoch, closed_out_epoch, last_epoch,
        last_closed_at_ns, last_background_at_ns, last_acknowledged_at_ns, last_closed_out_at_ns,
        last_in_flight_at_close, last_committed, last_committed_after_close, last_scheduled,
        last_finished, last_errored, last_commit_ns, last_scheduled_ns, last_finished_ns,
        last_all_finished_at_ns, halt, last_close_reason, records_listed, missing_reason,
        frames_in_flight, last_scheduled_after_background, last_finished_after_background,
        reserved,
    }
    W3DEngineStats {
        frames_encoded, frames_dropped, commands_applied, errors_queued, upload_bytes_total,
        draw_calls, instances, triangles, nodes_drawn, sample_count, reserved,
    }
    W3DRenderStats {
        prepass_draw_calls, ambient_occlusion_passes, nodes_lod_reduced, nodes_lod_culled,
        occlusion_culled_draws, occlusion_tested_instances, local_lights, light_tiles,
        transparency_draw_calls, frame_cpu_p50_us, frame_cpu_p95_us, frame_gpu_p50_us,
        frame_gpu_p95_us, upload_peak_kib, deferred_kib, deferred_peak_kib,
    }
    W3DRenderFeatureReport {
        frame, requested, resolved, effective, pending, status, requested_sample_count,
        sample_count, ambient_occlusion, bloom, tone_mapping, reserved,
    }
    W3DVertexAttribute { semantic, semantic_index, format, offset, shader_location }
    W3DMeshDesc {
        vertices, vertex_bytes, vertex_stride, attribute_count, attributes, indices,
        index_count, index_format, topology, usage,
    }
    W3DStandardVertex { position, normal, uv, color }
    W3DTextureDesc {
        pixels, width, height, srgb, mipmaps, reserved, filter, address_mode,
    }
    W3DMaterialDesc {
        kind, blend, cull, buffer_count, shader, base_color, textures, buffers, params,
        params_len, disable_depth_test, disable_depth_write, reserved,
    }
    W3DLodLevel { mesh, distance, reserved }
    W3DLightDesc {
        kind, position, color, intensity, range, direction, inner_angle, outer_angle, reserved,
    }
    W3DInstance { transform, tint }
    W3DNativeDeviceInfo {
        device, scene_color_format, output_format, apple_gpu_family, tile_shaders, simulator,
        reserved,
    }
    W3DNativeFrameInfo {
        stage, width, height, time_seconds, frame_index, view, projection, scene_color, output,
    }
    W3DNativeHooks {
        context, stages, device_ready, device_lost, encode, frame_dropped, release,
    }
    W3DCadenceTick { size, version, profile, adaptation, low_power, thermal, host_sample_ns, timestamp_offset_ns, target_offset_ns, period_ns, reserved }
    W3DCadenceStatus { size, version, flags, requested_profile, effective_profile, adaptation, reason, thermal, low_power, target_fps, surface, timed_ticks, mandatory_requests, cadence_requests, late, coalesced, superseded, rate_limited, invalid_timing, lead_blocked, admitted, submitted, observed_frame_commits, completed, present_calls, actual_presentation, reserved }
    W3DRendererProfile { size, version, sample_count, depth_format, render_flags, tone_mapping, forward_lighting, shadow_map_size, local_shadow_map_size, shadow_cascades, shadow_distance, shadow_split_lambda, shadow_cascade_blend, shadow_depth_bias, shadow_normal_bias, budget_flags, streaming_flags, reserved, scene_cpu_bytes, ordinary_upload_bytes_per_frame, stream_upload_bytes_per_frame, renderer_gpu_bytes, material_pipelines, idle_upload_bytes, pressure_stream_gpu_bytes, upload_budget, deferred_limit }
    W3DRendererCapabilities { size, version, available, device_flags, max_texture_dimension_2d, reserved, max_storage_buffer_binding_size }
    W3DProfileShadowReport { requested_size, recorded_size, casters, draw_calls, state, reserved }
    W3DProfileLightingReport { requested, effective, fallback, input_lights, selected_lights, excluded_by_cap, frustum_culled, view_cells, view_memberships, view_dispatches, view_bounds_rebuilt, reserved, view_mask_bytes, view_upload_bytes }
    W3DRenderDiagnostics { size, version, flags, refusal, frame_stage, width, height, sample_count, configured_sample_count, configured_depth_format, configured_render_flags, configured_tone_mapping, resolved_features, effective_features, feature_status, ambient_occlusion, bloom, tone_mapping, budget_limit, reserved, requested_revision, applied_revision, scene_revision, device_generation, budget_cap, budget_required, actual_presentation_ns, requested, shadows, lighting }
    W3DPostSettings { size, version, flags, ssao_resolution, bloom_max_levels, exposure, bloom_intensity, bloom_threshold, bloom_knee, bloom_radius, reserved }
    W3DPostDiagnostics { size, version, flags, reserved, profile, requested_post, configured_exposure, ao_resolution, ao_depth_extent, ao_raw_extent, ao_output_extent, bloom_base_extent, bloom_levels }
    W3DPbrMaterialDesc { size, version, blend, cull, flags, reserved, base_color, emissive, metallic, roughness, normal_scale, occlusion_strength, alpha_cutoff, textures, reserved_tail }
    W3DMaskMaterialDesc { size, version, cull, flags, base_color, alpha_cutoff, reserved, texture }
}

/// The names of the header's enumeration types; each is 32 bits wide.
#[doc(hidden)]
pub const ALL_ENUMS: &[&str] = &[
    "W3DStatus",
    "W3DAppPhase",
    "W3DCloseReason",
    "W3DSurfaceState",
    "W3DHalt",
    "W3DRefusal",
    "W3DDestroyResult",
    "W3DRenderMode",
    "W3DVertexSemantic",
    "W3DVertexFormat",
    "W3DIndexFormat",
    "W3DTopology",
    "W3DMeshUsage",
    "W3DPrimitive",
    "W3DFilter",
    "W3DAddressMode",
    "W3DMaterialKind",
    "W3DBlendMode",
    "W3DCullMode",
    "W3DNativeStage",
    "W3DRenderFeature",
    "W3DLightKind",
    "W3DCapability",
    "W3DFeatureStatus",
];
