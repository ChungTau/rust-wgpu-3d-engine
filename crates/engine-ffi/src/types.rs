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
