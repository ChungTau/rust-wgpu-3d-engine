/*
 * w3d_engine.h — C ABI of rust-wgpu-3d-engine.
 *
 * Licensed under either of Apache License, Version 2.0 or MIT license at your option.
 *
 * CONVENTIONS
 * -----------
 * Threads. Unless a function says otherwise it must be called on the UI thread: on iOS the
 * main thread, elsewhere the first thread that calls into the host. A call from another
 * thread changes nothing and returns W3D_STATUS_WRONG_THREAD. No function waits for GPU work,
 * for a drawable or for a frame. w3d_engine_poll_error may wait briefly for a lock that the
 * render thread holds only while it hands over queued messages.
 *
 * Handles. Every handle is an opaque 64-bit value; 0 is never a valid handle. A handle that
 * was destroyed, or never existed, is rejected with W3D_STATUS_INVALID_HANDLE: it is never
 * undefined behaviour to pass a stale handle.
 *
 * Ownership. Unless stated otherwise, the library copies every supplied buffer (vertices,
 * indices, pixels, shader source, parameter blocks) exactly once before the call returns.
 * The caller may free its memory immediately. Output parameters are written only on
 * W3D_STATUS_OK, unless stated otherwise. Every byte of a buffer given as raw bytes (`const
 * void *` with a length, and the pixels, vertices and parameter blocks of descriptions) must be
 * initialized, padding included: a structure copied into such a buffer must have its padding
 * set, for example by zero-filling the buffer first. The memory must stay live and unchanged for
 * the duration of the call. The library checks pointers for null and sizes for consistency; it
 * cannot check any of this.
 *
 * Descriptions. A structure passed by pointer (W3DHostConfig, W3DEngineConfig, W3DViewState,
 * W3DTextureDesc, W3DMeshDesc, W3DVertexAttribute, W3DMaterialDesc, W3DLightDesc, W3DInstance,
 * W3DLodLevel, W3DNativeHooks) is copied whole. Every field must be initialized, including
 * fields documented as ignored, reserved, or used only for another kind: reading an
 * uninitialized field is undefined behaviour even if its value is never used. Zero-initialise
 * the structure and then set fields (`W3DLightDesc desc = {0};` in C, `W3DLightDesc desc{};` in
 * C++; Swift's `W3DLightDesc()` does this). Padding between fields need not be set.
 *
 * Errors. Functions that return a W3DStatus run inside a panic guard: a Rust panic is caught
 * and reported as W3D_STATUS_PANIC. After a failure, w3d_last_error_message() returns a
 * description for the calling thread. The nine functions that return no status do not go
 * through that guard and do not fail the host: w3d_abi_version, w3d_library_capabilities,
 * w3d_version_string, w3d_last_error_message, w3d_shader_prelude and w3d_host_now_ns (constants,
 * copies and a clock, which would answer 0 if they ever panicked) and the three
 * w3d_native_pass_* encoder accessors (which answer null). None of them lets a panic cross the
 * boundary either. What no Rust guard can contain is outside this promise: invalid memory, a
 * Swift trap, an Objective-C or C++ exception, an allocation failure (which aborts; the copy of
 * a payload that cannot be allocated is refused with W3D_STATUS_REFUSED instead). Callbacks
 * given to the library (W3DNativeHooks) are called from Rust and must not throw or unwind: an
 * exception or a Swift error escaping one is undefined behaviour.
 *
 * Scene changes are applied asynchronously, in order, by the render thread before it encodes
 * the next frame. Problems found there (for example a device rejecting a shader) are queued
 * and read with w3d_engine_poll_error().
 *
 * Queue budget. Changes wait for the render thread, which applies them for every engine, with
 * or without a surface, once it has started (with the first surface the host opens). If an
 * engine enables upload_budget_16mib and reaches its target while it cannot draw, its remaining
 * changes wait until a frame can upload again. The functions that send a payload
 * (w3d_mesh_create, w3d_mesh_create_standard, w3d_mesh_create_static_unlit,
 * w3d_mesh_create_primitive, w3d_mesh_update_vertices,
 * w3d_texture_create, w3d_buffer_create, w3d_buffer_update, w3d_shader_create,
 * w3d_shader_create_with_msl_fragment, w3d_node_set_instances and w3d_node_set_immediates)
 * return W3D_STATUS_REFUSED with the waiting and limit byte counts in w3d_last_error_message()
 * when the payload would take the
 * engine's waiting changes past 512 MiB. Nothing is changed and no handle is allocated: retry
 * later, once the render thread has applied what waits. A single payload larger than the
 * budget is accepted when nothing waits, so no call is refused for good; but before the first
 * surface opens, nothing is applied, so a scene of more than 512 MiB cannot be loaded then.
 * No other function (removals included) is refused for this reason. The calls that copy a
 * caller-supplied payload check the budget before reading it or allocating its copy. When the
 * queue is full, this refusal is reported before errors that depend on the payload's content.
 * w3d_mesh_create_static_unlit checks admission using the original vertex and index byte sizes.
 * The queue charges only the packed vertices and indices it receives.
 * w3d_mesh_create_primitive checks the budget for the generated mesh after reading its
 * parameters (at most four floats).
 *
 * Mathematics. Matrices are column-major float[16] (the layout of simd_float4x4 and of GLSL).
 * The world is right-handed with +Y up; the camera looks down -Z; angles are radians; colours
 * are linear RGBA unless a parameter says sRGB; screen positions are in pixels with the
 * origin at the top-left corner.
 *
 * Versioning. w3d_abi_version() returns W3D_ABI_VERSION of the library that was linked.
 * Compare it with the header's value before calling anything else; a mismatch means the
 * header and the library do not belong together. The ABI revision describes the layout and
 * the functions only: what a given build has compiled in (the experimental Metal features) is
 * w3d_library_capabilities(), which does not change the revision.
 *
 * Experimental features. Every function and constant of this header exists in every build;
 * the experimental ones answer as follows when the build or the device lacks what they need.
 * "Build" is a W3DCapability bit missing from w3d_library_capabilities() (the experimental-metal
 * feature is off, the platform is not Apple's, or, for MSL fragment stages and order-independent
 * transparency, the iOS simulator); "device" is a build that has it, on a GPU that cannot run
 * it.
 *
 *   Entry point                              | build lacks it             | device lacks it
 *   -----------------------------------------+----------------------------+-------------------
 *   w3d_engine_set_native_hooks              | W3D_STATUS_UNSUPPORTED     | installed; stages
 *     (W3D_CAPABILITY_NATIVE_METAL)          |   (nothing installed, no   |   run (the device
 *                                            |   release)                 |   info says what
 *                                            |                            |   it offers)
 *   w3d_native_pass_*_encoder                | null                       | null if Metal
 *     (W3D_CAPABILITY_NATIVE_METAL)          |                            |   refuses one
 *   w3d_shader_create_with_msl_fragment      | W3D_STATUS_UNSUPPORTED,    | W3D_STATUS_OK; the
 *     (W3D_CAPABILITY_MSL_FRAGMENT)          |   after argument and       |   failure is queued
 *                                            |   queue checks (nothing    |   for poll_error and
 *                                            |   registered)              |   its materials are
 *                                            |                            |   not drawn
 *   W3D_RENDER_FEATURE_ORDER_INDEPENDENT_    | W3D_STATUS_OK, ignored:    | W3D_STATUS_OK,
 *     TRANSPARENCY in                        |   alpha-blended materials  |   ignored, as for
 *     w3d_engine_set_render_features         |   are sorted, and          |   a build that
 *     (W3D_CAPABILITY_ORDER_INDEPENDENT_     |   W3DRenderStats.          |   lacks it (a GPU
 *     TRANSPARENCY)                          |   transparency_draw_calls  |   other than an
 *     query: w3d_engine_effective_render_    |   stays 0; status          |   Apple GPU);
 *     features                               |   UNSUPPORTED_BUILD        |   status
 *                                            |                            |   UNSUPPORTED_DEVICE
 *
 * Extension trust tiers. What the C ABI lets an application add to the engine's frames falls in
 * the same tiers as the Rust API's extensions:
 *  - Restricted: the scene functions (meshes, textures, buffers, WGSL shaders validated before
 *    the call returns, materials, nodes, lights). They never hand out a GPU device, a command
 *    queue or any object that leads to one. A C or Swift application that installs no native
 *    hooks stays in this tier; C has no restricted hook of its own.
 *  - Trusted: native Metal hooks (w3d_engine_set_native_hooks, W3DNativeHooks and
 *    w3d_native_pass_*), present only with W3D_CAPABILITY_NATIVE_METAL. They receive the
 *    id<MTLDevice> and Metal encoders; a device can make command queues of its own, which the
 *    library cannot prevent. The contract of W3DNativeHooks (no command buffer, queue or
 *    drawable; no blocking) is the application's to keep; the engine checks only that no stage
 *    enqueued its command buffer.
 *  - Trusted input: MSL fragment stages (w3d_shader_create_with_msl_fragment). They receive no
 *    queue, but Metal Shading Language is passed to Metal unchecked, under its safety contract.
 */

#ifndef W3D_ENGINE_H
#define W3D_ENGINE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** ABI revision described by this header. */
#define W3D_ABI_VERSION 1u

/** Version of the additive, size-checked mobile structures. */
#define W3D_MOBILE_STRUCT_VERSION 1u
/** Immutable built-in metallic-roughness shader. */
#define W3D_SHADER_PBR UINT64_C(0xFFFFFFFF00000003)
/** Cull finite built-in draws outside the camera frustum. */
#define W3D_PROFILE_FRUSTUM_CULLING 16u
/** No depth buffer. */
#define W3D_PROFILE_DEPTH_NONE 0u
/** 32-bit floating depth. */
#define W3D_PROFILE_DEPTH_DEPTH32_FLOAT 1u
/** At least 24 depth bits. */
#define W3D_PROFILE_DEPTH_DEPTH24_PLUS 2u
/** Depth and 8-bit stencil. */
#define W3D_PROFILE_DEPTH_DEPTH24_PLUS_STENCIL8 3u
/** Floating depth and 8-bit stencil. */
#define W3D_PROFILE_DEPTH_DEPTH32_FLOAT_STENCIL8 4u
/** 16-bit normalized depth. */
#define W3D_PROFILE_DEPTH_DEPTH16_UNORM 5u
/** No tone mapping. */
#define W3D_PROFILE_TONE_NONE 0u
/** Exposure then clamp. */
#define W3D_PROFILE_TONE_CLAMP 1u
/** Reinhard curve. */
#define W3D_PROFILE_TONE_REINHARD 2u
/** ACES filmic fit. */
#define W3D_PROFILE_TONE_ACES 3u
/** Khronos PBR Neutral. */
#define W3D_PROFILE_TONE_NEUTRAL 4u
/** World-space CPU grid. */
#define W3D_PROFILE_LIGHTING_WORLD_GRID 0u
/** CPU-built view clusters. */
#define W3D_PROFILE_LIGHTING_VIEW_CPU 1u
/** GPU-built view clusters. */
#define W3D_PROFILE_LIGHTING_VIEW_GPU 2u
/** Evaluate all selected lights. */
#define W3D_PROFILE_LIGHTING_EXHAUSTIVE 3u
/** Requested route in effect. */
#define W3D_PROFILE_LIGHTING_FALLBACK_NONE 0u
/** Shared shader interface required. */
#define W3D_PROFILE_LIGHTING_FALLBACK_SHARED_INTERFACE 1u
/** Unsupported projection. */
#define W3D_PROFILE_LIGHTING_FALLBACK_PROJECTION 2u
/** View grid limit. */
#define W3D_PROFILE_LIGHTING_FALLBACK_GRID_LIMIT 3u
/** Compute unavailable. */
#define W3D_PROFILE_LIGHTING_FALLBACK_COMPUTE_SUPPORT 4u
/** Compute allocation or creation failed. */
#define W3D_PROFILE_LIGHTING_FALLBACK_COMPUTE_CREATION 5u
/** Mask creation failed. */
#define W3D_PROFILE_LIGHTING_FALLBACK_MASK_CREATION 6u
/** No local lights to cluster. */
#define W3D_PROFILE_LIGHTING_FALLBACK_NO_LOCAL_LIGHTS 7u
/** Existing grid inapplicable. */
#define W3D_PROFILE_LIGHTING_FALLBACK_WORLD_GRID 8u
/** Scene payload and arena cap. */
#define W3D_PROFILE_BUDGET_SCENE_CPU 1u
/** Ordinary upload cap per frame. */
#define W3D_PROFILE_BUDGET_ORDINARY_UPLOAD 2u
/** Stream staging cap per frame. */
#define W3D_PROFILE_BUDGET_STREAM_UPLOAD 4u
/** Logical ordinary GPU cap. */
#define W3D_PROFILE_BUDGET_RENDERER_GPU 8u
/** Material pipeline entry cap. */
#define W3D_PROFILE_BUDGET_MATERIAL_PIPELINES 16u
/** Retained idle upload capacity. */
#define W3D_PROFILE_BUDGET_IDLE_UPLOAD 32u
/** Target stream residence under pressure. */
#define W3D_PROFILE_BUDGET_PRESSURE_STREAM 64u
/** Ordered payload target. */
#define W3D_PROFILE_STREAM_UPLOAD_BUDGET 1u
/** Cap on retained dropped uploads. */
#define W3D_PROFILE_STREAM_DEFERRED_LIMIT 2u
/** A profile was requested. */
#define W3D_PROFILE_REPORT_AVAILABLE 1u
/** No frame for this request yet. */
#define W3D_PROFILE_REPORT_PENDING 2u
/** Matching frame evidence is available. */
#define W3D_PROFILE_REPORT_FRAME 4u
/** Effective per-feature report is available. */
#define W3D_PROFILE_REPORT_FEATURES 8u
/** Effective light culling is available. */
#define W3D_PROFILE_REPORT_LIGHTING 16u
/** Hard-budget failure is available. */
#define W3D_PROFILE_REPORT_BUDGET_VIOLATION 32u
/** A stream session was attached in this frame. */
#define W3D_PROFILE_REPORT_STREAM_ATTACHED 64u
/** Actual presentation evidence is available. */
#define W3D_PROFILE_REPORT_PRESENTATION 128u
/** The violation supplied a cap. */
#define W3D_PROFILE_REPORT_BUDGET_CAP 256u
/** The violation supplied a prospective size. */
#define W3D_PROFILE_REPORT_BUDGET_REQUIRED 512u
/** No refusal. */
#define W3D_PROFILE_REFUSAL_NONE 0u
/** Invalid render settings. */
#define W3D_PROFILE_REFUSAL_SETTINGS 1u
/** Invalid directional shadow settings. */
#define W3D_PROFILE_REFUSAL_SHADOWS 2u
/** Host cannot prove ordinary GPU retirement. */
#define W3D_PROFILE_REFUSAL_GPU_RETIREMENT 3u
/** Deferred cap requires the Apple host with CPU copies. */
#define W3D_PROFILE_REFUSAL_DEFERRED_LIMIT 4u
/** Profile upload target is zero. */
#define W3D_PROFILE_REFUSAL_UPLOAD_ALLOWANCE 5u
/** No new profile revision exists. */
#define W3D_PROFILE_REFUSAL_REVISION_EXHAUSTED 6u
/** No matching frame. */
#define W3D_PROFILE_FRAME_NONE 0u
/** Commands were recorded. */
#define W3D_PROFILE_FRAME_ENCODED 1u
/** The painter flushed admitted writes. */
#define W3D_PROFILE_FRAME_ADMITTED 2u
/** The queue returned positive submission evidence. */
#define W3D_PROFILE_FRAME_SUBMITTED 3u
/** Map disabled. */
#define W3D_PROFILE_SHADOW_DISABLED 0u
/** A shadow draw was recorded. */
#define W3D_PROFILE_SHADOW_RECORDED 1u
/** No positive shadow draw evidence. */
#define W3D_PROFILE_SHADOW_NO_DRAW_EVIDENCE 2u
/** No violation. */
#define W3D_PROFILE_LIMIT_NONE 0u
/** Scene CPU admission. */
#define W3D_PROFILE_LIMIT_SCENE_CPU 1u
/** Ordinary upload admission. */
#define W3D_PROFILE_LIMIT_ORDINARY_UPLOAD 2u
/** Renderer GPU admission. */
#define W3D_PROFILE_LIMIT_RENDERER_GPU 3u
/** Pipeline admission. */
#define W3D_PROFILE_LIMIT_MATERIAL_PIPELINES 4u
/** Unsupported budget scope. */
#define W3D_PROFILE_LIMIT_UNSUPPORTED 5u
/** Timestamp queries enabled. */
#define W3D_PROFILE_DEVICE_TIMESTAMPS 1u
/** Passthrough shader feature enabled. */
#define W3D_PROFILE_DEVICE_PASSTHROUGH_SHADERS 2u
/** Host has positive ordinary GPU retirement evidence. */
#define W3D_PROFILE_DEVICE_GPU_RETIREMENT 4u
/** Disable the depth test. */
#define W3D_TYPED_MATERIAL_NO_DEPTH_TEST 1u
/** Disable depth writes. */
#define W3D_TYPED_MATERIAL_NO_DEPTH_WRITE 2u
/** PBR alpha cutoff enabled. Standard masks always apply their cutoff. */
#define W3D_TYPED_MATERIAL_ALPHA_MASK 4u
/** 60 Hz, two-frame ordinary lead. */
#define W3D_CADENCE_PROFILE_QUALITY_60 0u
/** 60 Hz, one-frame ordinary lead. */
#define W3D_CADENCE_PROFILE_BALANCED_60 1u
/** 30 Hz, one-frame ordinary lead. */
#define W3D_CADENCE_PROFILE_SAVER_30 2u
/** No ordinary cadence target. */
#define W3D_CADENCE_PROFILE_ON_DEMAND 3u
/** Timing changes only on an explicit request. */
#define W3D_CADENCE_ADAPTATION_FIXED 0u
/** Allow lower cadence under power or thermal pressure. */
#define W3D_CADENCE_ADAPTATION_ADAPTIVE 1u
/** No thermal reading. */
#define W3D_CADENCE_THERMAL_UNKNOWN 0u
/** Nominal. */
#define W3D_CADENCE_THERMAL_NOMINAL 1u
/** Fair. */
#define W3D_CADENCE_THERMAL_FAIR 2u
/** Serious. */
#define W3D_CADENCE_THERMAL_SERIOUS 3u
/** Critical. */
#define W3D_CADENCE_THERMAL_CRITICAL 4u
/** Requested cadence is effective. */
#define W3D_CADENCE_REASON_REQUESTED 0u
/** Reduced for low power. */
#define W3D_CADENCE_REASON_LOW_POWER 1u
/** Reduced for heat. */
#define W3D_CADENCE_REASON_THERMAL 2u
/** Waiting for continuous cool observations. */
#define W3D_CADENCE_REASON_COOLING 3u
/** Host has published cadence observations. */
#define W3D_CADENCE_REPORT_AVAILABLE 1u
/** Live owner opted in to cadence. */
#define W3D_CADENCE_REPORT_EFFECTIVE 2u
/** Actual onscreen presentation is available. */
#define W3D_CADENCE_REPORT_PRESENTATION 4u
/** The post settings include bloom parameters. */
#define W3D_POST_SETTINGS_BLOOM 1u
/** Full-resolution AO estimator. */
#define W3D_POST_SSAO_FULL 0u
/** Half-resolution AO estimator. */
#define W3D_POST_SSAO_HALF 1u
/** The latest profile request includes explicit post settings. */
#define W3D_POST_REPORT_REQUESTED 1u
/** The matching frame recorded ambient-occlusion work. */
#define W3D_POST_REPORT_AO 2u
/** The matching frame recorded bloom work. */
#define W3D_POST_REPORT_BLOOM 4u
/** An unrecognized extension output code. Never an input value. */
#define W3D_MOBILE_UNKNOWN 4294967295u

/* ------------------------------------------------------------------------------------------
 * Handles
 * ---------------------------------------------------------------------------------------- */

/** A scene with its renderer. Created by w3d_engine_create. */
typedef uint64_t W3DEngine;
/** One attachment of an engine to a layer. Never reused. Reported by w3d_engine_tick. */
typedef uint64_t W3DSurface;
/** Scene resources. Each belongs to the engine that created it. */
typedef uint64_t W3DMesh;
typedef uint64_t W3DTexture;
typedef uint64_t W3DBuffer;
typedef uint64_t W3DShader;
typedef uint64_t W3DMaterial;
typedef uint64_t W3DNode;
/** A local (point or spot) light of an engine's scene. */
typedef uint64_t W3DLight;

/** The built-in unlit shader (colour x texture x vertex colour x tint). */
#define W3D_SHADER_UNLIT ((W3DShader)UINT64_C(0xFFFFFFFF00000001))
/** The built-in lit shader (Lambert, one directional light plus ambient). */
#define W3D_SHADER_STANDARD ((W3DShader)UINT64_C(0xFFFFFFFF00000002))

/* ------------------------------------------------------------------------------------------
 * Status codes and enumerations (all are 32-bit)
 * ---------------------------------------------------------------------------------------- */

typedef enum W3DStatus {
    W3D_STATUS_OK = 0,
    /** A handle is zero, stale, or belongs to another engine. */
    W3D_STATUS_INVALID_HANDLE = 1,
    /** A pointer is null, a size is inconsistent, or a value is out of range. */
    W3D_STATUS_INVALID_ARGUMENT = 2,
    /** Called from a thread other than the UI thread. Nothing was changed. */
    W3D_STATUS_WRONG_THREAD = 3,
    /** Not available on this platform or in this build. */
    W3D_STATUS_UNSUPPORTED = 4,
    /** The request is valid but cannot be honoured now (see the function's description). */
    W3D_STATUS_REFUSED = 5,
    /** WGSL source failed validation. The message has the diagnostic. */
    W3D_STATUS_SHADER_ERROR = 6,
    /** Mesh, image or material data failed validation. */
    W3D_STATUS_INVALID_DATA = 7,
    /** A panic was caught at the boundary. The host is in a failed state. */
    W3D_STATUS_PANIC = 8,
    /** An unexpected internal failure. */
    W3D_STATUS_INTERNAL = 9
} W3DStatus;

/** Application phase, as the platform reports it. */
typedef enum W3DAppPhase {
    W3D_APP_PHASE_INACTIVE = 0,
    W3D_APP_PHASE_BACKGROUND = 1,
    W3D_APP_PHASE_ACTIVE = 2
} W3DAppPhase;

/** Why GPU submission is being closed. */
typedef enum W3DCloseReason {
    /** The application will resign active. */
    W3D_CLOSE_REASON_RESIGN = 0,
    /** The application entered the background. */
    W3D_CLOSE_REASON_BACKGROUND = 1
} W3DCloseReason;

/** State of the current surface. */
typedef enum W3DSurfaceState {
    W3D_SURFACE_STATE_NONE = 0,
    W3D_SURFACE_STATE_OPENING = 1,
    W3D_SURFACE_STATE_RUNNING = 2,
    W3D_SURFACE_STATE_RESIZE_PENDING = 3,
    W3D_SURFACE_STATE_SURFACE_LOST = 4,
    W3D_SURFACE_STATE_DEVICE_LOST = 5,
    W3D_SURFACE_STATE_DETACHING = 6,
    /** The surface was dropped; w3d_surface_destroy will now retire it. */
    W3D_SURFACE_STATE_DROPPED = 7,
    W3D_SURFACE_STATE_DROPPED_WITH_ERROR = 8,
    /** The surface and its layer are kept for the rest of the process (see W3DHalt). */
    W3D_SURFACE_STATE_RETAINED = 9
} W3DSurfaceState;

/** How badly the host has stopped. Only W3D_HALT_NONE renders. */
typedef enum W3DHalt {
    W3D_HALT_NONE = 0,
    /** GPU work is unusually late; rendering resumes by itself when it finishes. */
    W3D_HALT_QUARANTINED = 1,
    /**
     * Completion of some GPU work could not be proven: its surface and layer are kept for the
     * rest of the process, and no new submission epoch or surface generation opens. This can
     * happen before the surface is detached (for example when a command buffer the host saw is
     * neither committed nor let go), not only at a detach.
     */
    W3D_HALT_RETAINED = 2,
    /** An unrecoverable error. No further rendering in this process. */
    W3D_HALT_FAILED = 3,
    /** The render thread panicked. Everything it owned is leaked on purpose. */
    W3D_HALT_POISONED = 4
} W3DHalt;

/** Why a tick did not open a surface. */
typedef enum W3DRefusal {
    W3D_REFUSAL_NONE = 0,
    /**
     * A surface is open already: this engine's own (nothing to open), or, for a tick that does
     * not own the live surface, the surface of another layer or engine (see w3d_engine_tick).
     */
    W3D_REFUSAL_ALREADY_OPEN = 1,
    W3D_REFUSAL_HALTED = 2,
    W3D_REFUSAL_DETACHING = 3,
    W3D_REFUSAL_NOT_CLOSED_OUT = 4,
    /** The application has not been continuously active for the settle interval yet. */
    W3D_REFUSAL_UNSETTLED = 5,
    /** The view is not in a window, is hidden, or has no size. */
    W3D_REFUSAL_NO_VIEW = 6,
    W3D_REFUSAL_SURFACE_RETRY = 7
} W3DRefusal;

/** Result of w3d_surface_destroy. */
typedef enum W3DDestroyResult {
    /** The surface is still in use; call again on a later tick. */
    W3D_DESTROY_REFUSED = 0,
    /** The layer was released. */
    W3D_DESTROY_RETIRED = 1,
    /** The layer was released; GPU work of this surface had ended with an error. */
    W3D_DESTROY_RETIRED_WITH_ERROR = 2
} W3DDestroyResult;

typedef enum W3DRenderMode {
    /**
     * One frame per tick. Scene changes and w3d_engine_request_frame between two ticks are
     * drawn by the next tick's frame and cost no frame of their own. If no tick comes within
     * 50 ms of the last one (one and a half tick periods for steady ticks slower than 30 Hz),
     * the render thread draws a change of the attached engine itself, as on demand; a change of
     * an engine without a view draws nothing.
     */
    W3D_RENDER_MODE_CONTINUOUS = 1,
    /** A frame only when the scene changed or one was requested. Idle scenes submit nothing. */
    W3D_RENDER_MODE_ON_DEMAND = 2
} W3DRenderMode;

typedef enum W3DVertexSemantic {
    W3D_VERTEX_SEMANTIC_POSITION = 0,
    W3D_VERTEX_SEMANTIC_NORMAL = 1,
    W3D_VERTEX_SEMANTIC_TANGENT = 2,
    W3D_VERTEX_SEMANTIC_TEXCOORD = 3,
    W3D_VERTEX_SEMANTIC_COLOR = 4,
    /** Application-defined. The engine attaches no meaning to it. */
    W3D_VERTEX_SEMANTIC_CUSTOM = 5
} W3DVertexSemantic;

typedef enum W3DVertexFormat {
    W3D_VERTEX_FORMAT_FLOAT32 = 0,
    W3D_VERTEX_FORMAT_FLOAT32X2 = 1,
    W3D_VERTEX_FORMAT_FLOAT32X3 = 2,
    W3D_VERTEX_FORMAT_FLOAT32X4 = 3,
    W3D_VERTEX_FORMAT_UINT8X4 = 4,
    W3D_VERTEX_FORMAT_UNORM8X4 = 5,
    W3D_VERTEX_FORMAT_SNORM8X4 = 6,
    W3D_VERTEX_FORMAT_UINT16X2 = 7,
    W3D_VERTEX_FORMAT_UINT16X4 = 8,
    W3D_VERTEX_FORMAT_UNORM16X2 = 9,
    W3D_VERTEX_FORMAT_UNORM16X4 = 10,
    W3D_VERTEX_FORMAT_SINT16X2 = 11,
    W3D_VERTEX_FORMAT_SINT16X4 = 12,
    W3D_VERTEX_FORMAT_UINT32 = 13,
    W3D_VERTEX_FORMAT_UINT32X2 = 14,
    W3D_VERTEX_FORMAT_UINT32X3 = 15,
    W3D_VERTEX_FORMAT_UINT32X4 = 16,
    W3D_VERTEX_FORMAT_SINT32 = 17,
    W3D_VERTEX_FORMAT_SINT32X2 = 18,
    W3D_VERTEX_FORMAT_SINT32X3 = 19,
    W3D_VERTEX_FORMAT_SINT32X4 = 20,
    W3D_VERTEX_FORMAT_FLOAT16X2 = 21,
    W3D_VERTEX_FORMAT_FLOAT16X4 = 22
} W3DVertexFormat;

typedef enum W3DIndexFormat {
    W3D_INDEX_FORMAT_NONE = 0,
    W3D_INDEX_FORMAT_UINT16 = 1,
    W3D_INDEX_FORMAT_UINT32 = 2
} W3DIndexFormat;

typedef enum W3DTopology {
    W3D_TOPOLOGY_POINT_LIST = 0,
    W3D_TOPOLOGY_LINE_LIST = 1,
    W3D_TOPOLOGY_LINE_STRIP = 2,
    W3D_TOPOLOGY_TRIANGLE_LIST = 3,
    W3D_TOPOLOGY_TRIANGLE_STRIP = 4
} W3DTopology;

typedef enum W3DMeshUsage {
    W3D_MESH_USAGE_STATIC = 0,
    /** The vertices will be updated with w3d_mesh_update_vertices. */
    W3D_MESH_USAGE_DYNAMIC = 1
} W3DMeshUsage;

typedef enum W3DPrimitive {
    /** A unit triangle with red, green and blue corners. No parameters. */
    W3D_PRIMITIVE_TRIANGLE = 0,
    /** A quad in the XY plane facing +Z. params: width, height. */
    W3D_PRIMITIVE_QUAD = 1,
    /** A plane in the XZ plane facing +Y. params: width, depth, subdivisions. */
    W3D_PRIMITIVE_PLANE = 2,
    /** A box. params: width, height, depth. */
    W3D_PRIMITIVE_CUBOID = 3,
    /** A UV sphere. params: radius, segments, rings. */
    W3D_PRIMITIVE_SPHERE = 4,
    /** A capped cylinder along Y. params: radius, height, segments. */
    W3D_PRIMITIVE_CYLINDER = 5,
    /** A torus around Y. params: major radius, minor radius, major segments, minor segments. */
    W3D_PRIMITIVE_TORUS = 6
} W3DPrimitive;

typedef enum W3DFilter {
    W3D_FILTER_LINEAR = 0,
    W3D_FILTER_NEAREST = 1
} W3DFilter;

typedef enum W3DAddressMode {
    W3D_ADDRESS_MODE_REPEAT = 0,
    W3D_ADDRESS_MODE_CLAMP_TO_EDGE = 1,
    W3D_ADDRESS_MODE_MIRROR_REPEAT = 2
} W3DAddressMode;

typedef enum W3DMaterialKind {
    /** The built-in unlit shader. */
    W3D_MATERIAL_KIND_UNLIT = 0,
    /** The built-in lit shader. */
    W3D_MATERIAL_KIND_LIT = 1,
    /** A shader created with w3d_shader_create; `params` is its uniform block. */
    W3D_MATERIAL_KIND_CUSTOM = 2
} W3DMaterialKind;

typedef enum W3DBlendMode {
    W3D_BLEND_MODE_OPAQUE = 0,
    W3D_BLEND_MODE_ALPHA = 1,
    W3D_BLEND_MODE_PREMULTIPLIED = 2,
    W3D_BLEND_MODE_ADDITIVE = 3,
    /**
     * Experimental: no fixed-function blending; the shader computes the final colour, typically
     * from the target's current colour read by an MSL fragment stage
     * (w3d_shader_create_with_msl_fragment). Drawn after opaque draws, back to front.
     */
    W3D_BLEND_MODE_PROGRAMMABLE = 4
} W3DBlendMode;

typedef enum W3DCullMode {
    W3D_CULL_MODE_BACK = 0,
    W3D_CULL_MODE_NONE = 1,
    W3D_CULL_MODE_FRONT = 2
} W3DCullMode;

/** Experimental. Where native Metal work runs within a frame (a bit each, for masks). */
typedef enum W3DNativeStage {
    /** Before the main pass. The scene colour texture's contents are undefined. */
    W3D_NATIVE_STAGE_BEFORE_MAIN_PASS = 1,
    /** After the main pass and its MSAA resolve: the scene colour texture holds the scene. */
    W3D_NATIVE_STAGE_AFTER_MAIN_PASS = 2,
    /** At the end of the frame, after everything else. */
    W3D_NATIVE_STAGE_AFTER_FRAME = 4
} W3DNativeStage;

/**
 * Optional passes of an engine's renderer: a mask of these values, for
 * w3d_engine_set_render_features. All are off by default. Those that need what the device or the
 * build lacks are ignored, not refused.
 */
typedef enum W3DRenderFeature {
    /**
     * Draws the depth of opaque nodes with a built-in shader in a pass of its own before the
     * main pass, so the main pass shades each pixel's front surface only. Pays when shading is
     * expensive and opaque surfaces overlap. Needs the depth buffer.
     */
    W3D_RENDER_FEATURE_DEPTH_PREPASS = 1,
    /**
     * Tests every instance of the prepass's nodes with static meshes against the view and a
     * hierarchical depth buffer on the GPU and draws only the visible ones (two phases, so no
     * pixel changes). Turns the depth prepass on. Pays when much of the scene is hidden behind
     * other opaque geometry. Needs the depth buffer and compute shaders.
     */
    W3D_RENDER_FEATURE_OCCLUSION_CULLING = 2,
    /**
     * Tiled lighting: the built-in lit shaders shade with up to 256 local lights instead of 16,
     * culled per fragment by a light grid built on the CPU. Needs no depth buffer, depth prepass
     * or compute shaders.
     */
    W3D_RENDER_FEATURE_TILED_LIGHTING = 4,
    /**
     * Experimental. Order-independent transparency: built-in materials with
     * W3D_BLEND_MODE_ALPHA or W3D_BLEND_MODE_PREMULTIPLIED are combined by weighted blended
     * order-independent transparency in tile memory instead of being sorted. Needs an Apple GPU
     * (not the simulator) and a library with W3D_CAPABILITY_ORDER_INDEPENDENT_TRANSPARENCY (built
     * with the experimental-metal feature, the default); otherwise accepted and ignored.
     */
    W3D_RENDER_FEATURE_ORDER_INDEPENDENT_TRANSPARENCY = 8
} W3DRenderFeature;

/** The kind of a local light (W3DLightDesc.kind). */
typedef enum W3DLightKind {
    /** A point light, shining in every direction. */
    W3D_LIGHT_KIND_POINT = 0,
    /** A spot light, shining in a cone. */
    W3D_LIGHT_KIND_SPOT = 1
} W3DLightKind;

/**
 * What a build of the library has compiled in: a mask of these values, from
 * w3d_library_capabilities. A fact of the build (its features and target), not of the device
 * and not of the ABI revision. See "Experimental features" at the top for what each entry point
 * answers without it.
 */
typedef enum W3DCapability {
    /** Native Metal hooks (w3d_engine_set_native_hooks, w3d_native_pass_*): Apple platforms,
     *  including the simulator, with the experimental-metal feature. */
    W3D_CAPABILITY_NATIVE_METAL = 1,
    /** MSL fragment stages (w3d_shader_create_with_msl_fragment): as NATIVE_METAL, but not in
     *  the iOS simulator. */
    W3D_CAPABILITY_MSL_FRAGMENT = 2,
    /** W3D_RENDER_FEATURE_ORDER_INDEPENDENT_TRANSPARENCY: as MSL_FRAGMENT. It still needs an
     *  Apple GPU at run time. */
    W3D_CAPABILITY_ORDER_INDEPENDENT_TRANSPARENCY = 4
} W3DCapability;

/**
 * Whether a render feature was in effect in a frame and, if it was requested but not in effect,
 * why (W3DRenderFeatureReport). The values are stable; later revisions may add reasons, which an
 * application should treat as "requested, not in effect".
 */
typedef enum W3DFeatureStatus {
    /** Not requested, not in effect. */
    W3D_FEATURE_STATUS_OFF = 0,
    /** Requested and in effect. */
    W3D_FEATURE_STATUS_ON = 1,
    /** Not requested, but in effect because another feature in effect needs it (ambient
     *  occlusion and occlusion culling run the depth prepass). */
    W3D_FEATURE_STATUS_IMPLIED = 2,
    /** Requested; this build does not include it (order-independent transparency without
     *  W3D_CAPABILITY_ORDER_INDEPENDENT_TRANSPARENCY). */
    W3D_FEATURE_STATUS_UNSUPPORTED_BUILD = 3,
    /** Requested; the device cannot run it (its limits, features or GPU), or its pipeline could
     *  not be made. */
    W3D_FEATURE_STATUS_UNSUPPORTED_DEVICE = 4,
    /** Requested; the encoded settings have no depth buffer. */
    W3D_FEATURE_STATUS_NO_DEPTH_BUFFER = 5,
    /** Requested; frame hooks with an intermediate format own the output, so the renderer does
     *  not tone map (nor bloom) for them. */
    W3D_FEATURE_STATUS_OVERRIDDEN = 6,
    /** Requested; a feature it needs is not in effect (bloom without tone mapping). */
    W3D_FEATURE_STATUS_MISSING_PREREQUISITE = 7
} W3DFeatureStatus;

/* ------------------------------------------------------------------------------------------
 * Structures
 * ---------------------------------------------------------------------------------------- */

/** Process-wide host settings. Zero-initialise for the defaults. */
typedef struct W3DHostConfig {
    /**
     * How long the application must stay active before rendering resumes. 0 = 50 ms.
     * The first activation of the process skips this wait.
     */
    uint64_t settle_ns;
    /** A W3DRenderMode. 0 = continuous. */
    uint32_t render_mode;
    /**
     * Bytes of per-draw immediate data (`var<immediate>` in WGSL) the device enables: 0 (off)
     * or a multiple of 4 up to 256. Shaders with a larger immediate block cannot be used.
     */
    uint32_t immediate_size;
} W3DHostConfig;

/** Engine settings. Zero-initialise for the defaults. */
typedef struct W3DEngineConfig {
    /** MSAA sample count: 1, 2, 4 or 8. 0 = 4. Clamped to what the device supports. */
    uint32_t sample_count;
    /** Disable the depth buffer. */
    bool no_depth;
    /**
     * Free mesh and texture bytes after their first upload. Saves memory; such resources
     * cannot be restored automatically after a device loss.
     */
    bool release_cpu_copies;
    /**
     * Per-frame target for applying queued payloads, in units of 16 MiB (1 to 255).
     * 0 disables the budget. The frame includes the command that reaches the target, so a
     * single large command can exceed it. A large load can appear over several frames.
     */
    uint8_t upload_budget_16mib;
    /** Set to zero. */
    uint8_t reserved[1];
} W3DEngineConfig;

/** The view that hosts the layer, as seen at this tick. Sizes are pixels, not points.
 *  Zero-initialise, then set fields. */
typedef struct W3DViewState {
    uint32_t width_px;
    uint32_t height_px;
    /** Pixels per point. */
    float scale;
    /** The view is in a window. */
    bool in_window;
    /** The view, or an ancestor, is hidden. */
    bool hidden;
    uint8_t reserved[2];
} W3DViewState;

/** Result of w3d_engine_tick. Written on every call that returns W3D_STATUS_OK. */
typedef struct W3DTick {
    /** The surface this tick opened, or 0. */
    W3DSurface opened;
    /** The current surface, or 0. */
    W3DSurface surface;
    /** A W3DSurfaceState. */
    uint32_t state;
    /** A W3DHalt. */
    uint32_t halt;
    /** A W3DRefusal: why no surface was opened by this tick. */
    uint32_t refusal;
    /**
     * Keep the display link running. False when nothing needs a tick: on-demand mode with an
     * idle scene and nothing pending. Resume ticking after any scene change, a call to
     * w3d_engine_request_frame, a layout change or a lifecycle event.
     */
    bool wants_tick;
    uint8_t reserved[3];
} W3DTick;

/**
 * Host status. The startup fields measure elapsed time from the first successful host
 * configuration and keep the first value for the lifetime of the process. Values are whole
 * milliseconds rounded down and clamped to 1..65535. A field is 0 until its milestone is
 * reported.
 */
typedef struct W3DHostStatus {
    W3DSurface surface;
    /** Frames presented by the current surface. */
    uint64_t presented;
    /** Host clock time of the last present, or 0. See w3d_host_now_ns. */
    uint64_t last_present_ns;
    /** A W3DSurfaceState. */
    uint32_t state;
    /** A W3DHalt. */
    uint32_t halt;
    /** GPU submission is currently admitted. */
    bool live;
    /**
     * The layer gave no drawable several times in a row (for example while the view is
     * covered); the host retries once a second while submission is admitted. Cleared when a
     * drawable is acquired, the size changes or submission opens again.
     */
    bool drawable_unavailable;
    /** First tick that opened an epoch for a view. */
    uint16_t startup_opened_ms;
    /** First successful rendering device open. */
    uint16_t startup_device_ms;
    /** First frame present reported by the host. */
    uint16_t startup_presented_ms;
} W3DHostStatus;

/**
 * Counters that let an application, or a test on a real device, check the lifecycle
 * guarantees. Plain facts; nothing here is graded. Times are host clock nanoseconds; 0 means
 * "not recorded".
 */
typedef struct W3DDiagnostics {
    /* Totals for the process. */
    uint64_t devices;
    uint64_t buffers_created;
    uint64_t buffers_committed;
    uint64_t buffers_scheduled;
    uint64_t buffers_completed;
    uint64_t buffers_errored;
    /**
     * Command buffers first seen committed after the render thread acknowledged a close (its
     * closing snapshot). Must stay 0. A frame section admitted before the close may still
     * commit after last_closed_at_ns: see last_commit_ns. last_scheduled_after_background is
     * the fact Apple's background rule is about.
     */
    uint64_t commits_after_close;
    /** Command buffers committed outside an admitted section. Must stay 0. */
    uint64_t commits_outside_sections;
    uint64_t created_after_close;
    /** Frames encoded but not admitted, and therefore dropped uncommitted. */
    uint64_t frames_dropped;
    /** Command buffers created on a thread the observer does not watch. Must stay 0. */
    uint64_t unseen;
    /** Messages the observed queue forwarded without recording. Must stay 0. */
    uint64_t forwarded;
    uint64_t handlers_after_let_go;
    uint64_t handler_failures;
    uint64_t admissions_refused;
    uint64_t device_losses;
    uint64_t surfaces_dropped;
    uint64_t surfaces_dropped_with_error;
    uint64_t surfaces_retained;
    uint64_t epochs_closed_out;
    uint64_t acknowledged_epoch;
    uint64_t closed_out_epoch;
    /* The most recently closed epoch (all 0 if none was closed yet). */
    uint64_t last_epoch;
    uint64_t last_closed_at_ns;
    uint64_t last_background_at_ns;
    uint64_t last_acknowledged_at_ns;
    uint64_t last_closed_out_at_ns;
    uint64_t last_in_flight_at_close;
    uint64_t last_committed;
    uint64_t last_committed_after_close;
    uint64_t last_scheduled;
    uint64_t last_finished;
    uint64_t last_errored;
    uint64_t last_commit_ns;
    uint64_t last_scheduled_ns;
    uint64_t last_finished_ns;
    uint64_t last_all_finished_at_ns;
    /** A W3DHalt. */
    uint32_t halt;
    /**
     * 0 if no epoch was closed yet; otherwise 1 = resign, 2 = background (a W3DCloseReason
     * plus 1), 3 = a detach (w3d_surface_detach).
     */
    uint32_t last_close_reason;
    /** Records currently held by the observer. */
    uint32_t records_listed;
    /** 0, or a code for the evidence that is missing (see the documentation). */
    uint32_t missing_reason;
    uint32_t frames_in_flight;
    /** A buffer of the last closed epoch was scheduled after the background was entered. */
    bool last_scheduled_after_background;
    /** A buffer of the last closed epoch finished after the background was entered. */
    bool last_finished_after_background;
    uint8_t reserved[2];
} W3DDiagnostics;

/** Per-engine counters of the most recent frame and of the engine's lifetime. */
typedef struct W3DEngineStats {
    uint64_t frames_encoded;
    uint64_t frames_dropped;
    uint64_t commands_applied;
    uint64_t errors_queued;
    uint64_t upload_bytes_total;
    uint32_t draw_calls;
    uint32_t instances;
    uint32_t triangles;
    uint32_t nodes_drawn;
    uint32_t sample_count;
    uint32_t reserved;
} W3DEngineStats;

/**
 * Optional pass counters of the most recent frame and the host's frame timings.
 * The timings cover the last 128 presented frames in the process and are updated periodically.
 * The library reports them for the engine that owns the current surface. Each timing is zero
 * until sampled and for other engines.
 */
typedef struct W3DRenderStats {
    /** Draw calls of the depth prepass. */
    uint32_t prepass_draw_calls;
    /** Ambient occlusion passes: 2 with ambient occlusion, otherwise 0. */
    uint32_t ambient_occlusion_passes;
    /** Visible nodes drawn with one of their coarser levels of detail. */
    uint32_t nodes_lod_reduced;
    /** Visible nodes hidden because they are beyond their cull distance. */
    uint32_t nodes_lod_culled;
    /** Draws whose instances occlusion culling tested on the GPU. */
    uint32_t occlusion_culled_draws;
    /** Instances of those draws, all tested (how many were drawn is known on the GPU only). */
    uint32_t occlusion_tested_instances;
    /** Local lights shaded with (see w3d_light_create). */
    uint32_t local_lights;
    /** Columns of the light grid the frame culled its local lights with (64 x 64), or 0 when it shaded every local light at every fragment. */
    uint32_t light_tiles;
    /** Draw calls that added to the order-independent transparency sums (also in draw_calls). */
    uint32_t transparency_draw_calls;
    /** Median render-thread time (encode, uploads, submit and present), in microseconds. */
    uint32_t frame_cpu_p50_us;
    /** 95th percentile of the render-thread time, in microseconds. */
    uint32_t frame_cpu_p95_us;
    /** Median GPU time, in microseconds. */
    uint32_t frame_gpu_p50_us;
    /** 95th percentile of the GPU time, in microseconds. */
    uint32_t frame_gpu_p95_us;
    /** Largest upload in one frame, in whole KiB, saturating at UINT32_MAX. */
    uint32_t upload_peak_kib;
    /** Pending upload data kept from dropped frames, in whole KiB, saturating at UINT32_MAX. */
    uint32_t deferred_kib;
    /** Peak pending upload data kept from dropped frames, in whole KiB, saturating at UINT32_MAX. */
    uint32_t deferred_peak_kib;
} W3DRenderStats;

/**
 * Requested and effective render features of an engine (w3d_engine_effective_render_features).
 * Filled in by the library. 104 bytes, 8-byte aligned.
 *
 * "Effective" is what the settings, the scene, the build and the device allow; it does not say
 * that the frame had work for a feature (order-independent transparency is ON in a frame
 * without blended materials). What each pass did is W3DRenderStats.
 */
typedef struct W3DRenderFeatureReport {
    /** W3DEngineStats.frames_encoded when the report was read: the reported frame is that one or
     *  an earlier one. 0 while no frame is reported. */
    uint64_t frame;
    /** Feature mask from the latest host-installable settings request. */
    uint32_t requested;
    /** The W3DRenderFeature mask the reported frame was encoded with; 0 while no frame is
     *  reported. */
    uint32_t resolved;
    /** The W3DRenderFeature mask in effect in the reported frame (ON or IMPLIED). */
    uint32_t effective;
    /** 1 when no encoded report is available, or its feature mask or requested sample count
     *  differs from the latest host-installable request. Other changes may leave this at 0. */
    uint32_t pending;
    /** A W3DFeatureStatus per W3DRenderFeature bit index: [0] depth prepass, [1] occlusion
     *  culling, [2] tiled lighting, [3] order-independent transparency; the others 0. */
    uint32_t status[8];
    /** MSAA count from the latest host-installable settings request. */
    uint32_t requested_sample_count;
    /** The MSAA sample count of the reported frame's attachments, below the count requested at encode
     *  if required by the device; 0 while no frame is reported. */
    uint32_t sample_count;
    /** W3DFeatureStatus of the scene's ambient occlusion (w3d_scene_set_ambient_occlusion):
     *  requested while its intensity is above 0. */
    uint32_t ambient_occlusion;
    /** W3DFeatureStatus of the scene's bloom (w3d_engine_set_renderer_profile_with_post). */
    uint32_t bloom;
    /** W3DFeatureStatus of tone mapping (W3DRendererProfile.tone_mapping). */
    uint32_t tone_mapping;
    /** Zero. Later revisions may fill them. */
    uint32_t reserved[7];
} W3DRenderFeatureReport;

/** One attribute of a vertex layout. */
typedef struct W3DVertexAttribute {
    /** A W3DVertexSemantic. */
    uint32_t semantic;
    /** Set index for TEXCOORD and COLOR; the application's id for CUSTOM; otherwise 0. */
    uint32_t semantic_index;
    /** A W3DVertexFormat. */
    uint32_t format;
    /** Byte offset inside one vertex. */
    uint32_t offset;
    /** @location in the vertex shader. 0..10; 11..15 are reserved for instance data. */
    uint32_t shader_location;
} W3DVertexAttribute;

/** Interleaved geometry with an arbitrary vertex layout. Zero-initialise, then set fields. */
typedef struct W3DMeshDesc {
    /** `vertex_bytes` bytes, every one initialized (padding included; see Ownership). */
    const void *vertices;
    /** Size of `vertices` in bytes: a multiple of `vertex_stride`. */
    size_t vertex_bytes;
    /** Bytes per vertex: a multiple of 4. */
    uint32_t vertex_stride;
    uint32_t attribute_count;
    /** `attribute_count` attributes. A FLOAT32X3 position at location 0 is required. */
    const W3DVertexAttribute *attributes;
    /** `index_count` indices of `index_format`, or null for non-indexed geometry. */
    const void *indices;
    uint32_t index_count;
    /** A W3DIndexFormat. */
    uint32_t index_format;
    /** A W3DTopology. */
    uint32_t topology;
    /** A W3DMeshUsage. */
    uint32_t usage;
} W3DMeshDesc;

/** The vertex of the standard layout: locations 0 position, 1 normal, 2 uv, 3 colour. */
typedef struct W3DStandardVertex {
    float position[3];
    float normal[3];
    float uv[2];
    /** Linear RGBA. */
    float color[4];
} W3DStandardVertex;

/** An RGBA8 image, rows top to bottom, 4 bytes per pixel, no row padding. Zero-initialise, then
 *  set fields. */
typedef struct W3DTextureDesc {
    /** width * height * 4 initialized bytes. */
    const uint8_t *pixels;
    uint32_t width;
    uint32_t height;
    /** The bytes are sRGB-encoded colour (true for ordinary images). */
    bool srgb;
    /** Generate a full mip chain. */
    bool mipmaps;
    uint8_t reserved[2];
    /** A W3DFilter. */
    uint32_t filter;
    /** A W3DAddressMode. */
    uint32_t address_mode;
} W3DTextureDesc;

/** A material. Zero-initialise, then set what is needed. */
typedef struct W3DMaterialDesc {
    /** A W3DMaterialKind. */
    uint32_t kind;
    /** A W3DBlendMode. */
    uint32_t blend;
    /** A W3DCullMode. */
    uint32_t cull;
    /** Number of entries of `buffers` in use (0..4). */
    uint32_t buffer_count;
    /** Custom materials only. */
    W3DShader shader;
    /** Built-in materials: linear RGBA base colour. Alpha below 1 needs a blend mode. */
    float base_color[4];
    /** Texture slots; 0 = none. Built-in materials use slot 0 as the base colour texture. */
    W3DTexture textures[4];
    /** Application storage buffers, bound read-only in bind group 2, bindings 0..3. */
    W3DBuffer buffers[4];
    /** Custom materials: the uniform block, copied. At most 256 bytes, a multiple of 16, every
     *  one initialized (padding included; see Ownership). */
    const void *params;
    size_t params_len;
    bool disable_depth_test;
    bool disable_depth_write;
    uint8_t reserved[6];
} W3DMaterialDesc;

/** One coarser level of detail of a node, for w3d_node_set_lod. Zero-initialise, then set
 *  fields. */
typedef struct W3DLodLevel {
    /** The mesh drawn at this level: any mesh of the same engine, any vertex layout. */
    W3DMesh mesh;
    /** Camera distance, in world units, from which this level is used. */
    float distance;
    uint32_t reserved;
} W3DLodLevel;

/**
 * A local light, for w3d_light_create and w3d_light_update. It falls off with the inverse square
 * of the distance and fades smoothly to zero at `range`. Zero-initialise, then set fields: the
 * fields a point light ignores must be initialized too (see Descriptions).
 */
typedef struct W3DLightDesc {
    /** A W3DLightKind. */
    uint32_t kind;
    /** World-space position. Finite. */
    float position[3];
    /** Linear RGB. Finite, not negative. */
    float color[3];
    /** Strength at distance 1, in the units of the directional light's intensity. Finite, not
     * negative. */
    float intensity;
    /** Distance at which the light has faded to zero, in world units. Positive and finite. */
    float range;
    /** Spot lights: the direction the cone points in (into the scene). Finite and non-zero; the
     * library normalises it. Ignored for point lights, but must be initialized. */
    float direction[3];
    /** Spot lights: the half-angle in radians inside which the light is at full strength.
     * 0 <= inner_angle <= outer_angle. Ignored for point lights, but must be initialized. */
    float inner_angle;
    /** Spot lights: the half-angle in radians outside which the light is dark, up to pi/2. The
     * light fades between the two angles. Ignored for point lights, but must be initialized. */
    float outer_angle;
    /** Ignored. Set to 0. */
    uint32_t reserved[4];
} W3DLightDesc;

/** One instance of an instanced node. */
typedef struct W3DInstance {
    /** Column-major, relative to the node's transform. */
    float transform[16];
    /** Linear RGBA multiplier. */
    float tint[4];
} W3DInstance;

/** Experimental. The Metal device, as native hooks are told of it. Filled in by the library. */
typedef struct W3DNativeDeviceInfo {
    /** id<MTLDevice>, borrowed for the call. Keep only objects created on it. */
    void *device;
    /** MTLPixelFormat of the scene colour texture. */
    uint64_t scene_color_format;
    /** MTLPixelFormat of the output texture. */
    uint64_t output_format;
    /** The highest MTLGPUFamilyAppleN supported; 0 if none. */
    uint32_t apple_gpu_family;
    /** Tile shaders and imageblocks are available (Apple GPU family 4 or later, not the
     *  simulator). */
    bool tile_shaders;
    /** The process runs in the iOS simulator. */
    bool simulator;
    uint8_t reserved[2];
} W3DNativeDeviceInfo;

/** Experimental. One stage of one frame, as native hooks see it. Filled in by the library;
 *  valid for the call it is passed to. */
typedef struct W3DNativeFrameInfo {
    /** A W3DNativeStage. */
    uint32_t stage;
    uint32_t width;
    uint32_t height;
    /** Scene time in seconds. */
    float time_seconds;
    /** Frames encoded before this one. */
    uint64_t frame_index;
    /** The camera's view matrix, column-major. */
    float view[16];
    /** The camera's projection matrix for the output's aspect, column-major, depth 0..1. */
    float projection[16];
    /** id<MTLTexture> the main pass renders into (single-sampled), borrowed for the call. */
    void *scene_color;
    /** id<MTLTexture> of the frame's output (the drawable's texture), borrowed for the call. */
    void *output;
} W3DNativeFrameInfo;

/** The stages to encode this frame: a mask of W3DNativeStage values. */
typedef uint32_t (*W3DNativeStagesFn)(void *context);
/** A device is ready, or the frame's pixel formats changed: create pipeline states here. */
typedef void (*W3DNativeDeviceReadyFn)(void *context, const W3DNativeDeviceInfo *info);
/** Encodes one stage through `pass` (see w3d_native_pass_*), an opaque token valid for this call
 *  only, never to be dereferenced. Returning false drops the frame, removes the hooks and queues
 *  an error for w3d_engine_poll_error. */
typedef bool (*W3DNativeEncodeFn)(void *context, const W3DNativeFrameInfo *frame, void *pass);
/** A notification that carries only the context. */
typedef void (*W3DNativeContextFn)(void *context);

/**
 * Experimental. Native Metal work encoded into stages of every frame. Filled in by the caller
 * and copied by w3d_engine_set_native_hooks. Zero-initialise, then set fields (a null function
 * is a zero field).
 *
 * Every function is called from Rust and must return normally: never throw an Objective-C or
 * C++ exception, let a Swift error escape, or longjmp out of it.
 *
 * Every function is called on the render thread, never on the UI thread, while a frame is
 * encoded and before it is admitted for submission. Each stage the mask names is a Metal command
 * buffer of its own, made through the engine's observed command queue and committed with the
 * rest of the frame by one submit, or dropped with it. The functions must:
 *  - encode only into encoders that w3d_native_pass_* return, and never end them;
 *  - keep no encoder, texture or pass beyond the call;
 *  - never reach a command buffer, command queue or drawable (no commit, enqueue, present,
 *    wait or handlers), and make no command queue of their own;
 *  - not block (no waiting for the GPU, the main thread or a lock it holds); compile shaders and
 *    make pipeline states in device_ready.
 * Breaking these defeats what keeps GPU work from running in the background and surfaces from
 * being freed while in use. The engine checks after every stage that its command buffer was not
 * enqueued; if it was, the stage fails.
 */
typedef struct W3DNativeHooks {
    /** Passed to every function. Must stay valid until release. */
    void *context;
    /** Required. */
    W3DNativeStagesFn stages;
    /** May be null. */
    W3DNativeDeviceReadyFn device_ready;
    /** May be null. The device is gone: forget every object created on it. */
    W3DNativeContextFn device_lost;
    /** Required. */
    W3DNativeEncodeFn encode;
    /** May be null. The frame last encoded was dropped: none of its stages will run. */
    W3DNativeContextFn frame_dropped;
    /** May be null. Called exactly once, after every other call, when the engine lets go of the
     *  hooks: on the render thread; on the calling thread if the engine's scene is gone; or, if
     *  the render thread has not started when the engine is destroyed, on the thread that calls
     *  w3d_engine_destroy, before it returns. */
    W3DNativeContextFn release;
} W3DNativeHooks;

/* ------------------------------------------------------------------------------------------
 * Library
 * ---------------------------------------------------------------------------------------- */

/** The ABI revision of the linked library. Any thread. */
uint32_t w3d_abi_version(void);

/**
 * What the linked library has compiled in: a mask of W3DCapability values. Constant for the
 * process; independent of the ABI revision; never fails and needs no host. Whether the device
 * can run a capability is still decided at run time. Any thread.
 */
uint32_t w3d_library_capabilities(void);

/**
 * Copies the library version (for example "0.1.0") into `buf` as a NUL-terminated string,
 * truncating if needed. Returns the length of the full string without the terminator.
 * `buf` may be null if `cap` is 0. Any thread.
 */
size_t w3d_version_string(char *buf, size_t cap);

/**
 * Copies the description of the calling thread's most recent failure into `buf`, as
 * w3d_version_string does. Returns 0 if this thread has had no failure. Any thread.
 */
size_t w3d_last_error_message(char *buf, size_t cap);

/**
 * Copies the WGSL prelude for custom material shaders into `buf`, as w3d_version_string does,
 * and returns its full length. The prelude declares the engine's frame globals
 * (@group(0) @binding(0)), the per-instance vertex inputs (locations 11..15) and the helpers of
 * the built-in shaders. The engine prepends nothing to a custom shader: begin the source given
 * to w3d_shader_create with this text. Any thread.
 */
size_t w3d_shader_prelude(char *buf, size_t cap);

/* ------------------------------------------------------------------------------------------
 * Host: process-wide lifecycle. One surface can be live at a time.
 * ---------------------------------------------------------------------------------------- */

/**
 * Sets the host's configuration, once per process. Optional: the first w3d_engine_tick
 * configures the defaults (keeping the render mode chosen with w3d_host_set_render_mode), and
 * a later call returns W3D_STATUS_REFUSED, as does a second call. `config` may be null.
 *
 * Phase reports may come before or after configuration. The first activation skips the settle
 * interval. After the app leaves the active phase, later activations wait the configured
 * interval from the most recent ACTIVE report. Configuring does not reset the activation time.
 *
 * The first successful configuration starts Metal's shader compiler on a utility thread.
 * Set W3D_PREWARM=0 in the environment to disable it.
 */
W3DStatus w3d_host_configure(const W3DHostConfig *config);

/**
 * Closes GPU submission. This MUST be the first statement of the application's
 * will-resign-active and did-enter-background handlers. Cannot fail on the UI thread.
 */
W3DStatus w3d_host_close(W3DCloseReason reason);

/**
 * Reports the application phase: ACTIVE from did-become-active, INACTIVE from
 * will-enter-foreground and (after w3d_host_close) from will-resign-active, BACKGROUND
 * (after w3d_host_close) from did-enter-background.
 */
W3DStatus w3d_host_app_phase(W3DAppPhase phase);

/** Reports a memory warning: rebuildable caches are dropped on the render thread. */
W3DStatus w3d_host_memory_warning(void);

/** Chooses continuous or on-demand rendering. */
W3DStatus w3d_host_set_render_mode(W3DRenderMode mode);

/** Reads the host's status. */
W3DStatus w3d_host_status(W3DHostStatus *out);

/** Timed owner tick. Clock offsets are relative to the paired app clock sample. */
typedef struct W3DCadenceTick {
    /** Size in bytes of this structure. */
    uint32_t size;
    /** W3D_MOBILE_STRUCT_VERSION. */
    uint32_t version;
    /** A W3D_CADENCE_PROFILE_* value. */
    uint32_t profile;
    /** A W3D_CADENCE_ADAPTATION_* value. */
    uint32_t adaptation;
    /** 0 or 1. */
    uint32_t low_power;
    /** A W3D_CADENCE_THERMAL_* value. */
    uint32_t thermal;
    /** Paired host uptime sampled with w3d_host_now_ns. */
    uint64_t host_sample_ns;
    /** Display link timestamp minus the paired application clock sample. */
    int64_t timestamp_offset_ns;
    /** Display link target minus the paired application clock sample. */
    int64_t target_offset_ns;
    /** Display link period in nanoseconds. */
    uint64_t period_ns;
    /** Zero. */
    uint64_t reserved;
} W3DCadenceTick;

/** Process-scope pacing observations. The counts can advance independently. */
typedef struct W3DCadenceStatus {
    /** Size in bytes of this structure. */
    uint32_t size;
    /** W3D_MOBILE_STRUCT_VERSION. */
    uint32_t version;
    /** W3D_CADENCE_REPORT_* availability bits. */
    uint32_t flags;
    /** A W3D_CADENCE_PROFILE_* value. */
    uint32_t requested_profile;
    /** The effective W3D_CADENCE_PROFILE_* value. */
    uint32_t effective_profile;
    /** A W3D_CADENCE_ADAPTATION_* value. */
    uint32_t adaptation;
    /** A W3D_CADENCE_REASON_* value. */
    uint32_t reason;
    /** A W3D_CADENCE_THERMAL_* value. */
    uint32_t thermal;
    /** 0 or 1. */
    uint32_t low_power;
    /** Effective requested frame rate, or zero in on-demand mode. */
    uint32_t target_fps;
    /** Owner surface generation, or zero. */
    uint64_t surface;
    /** Timed ticks from a live owner. */
    uint64_t timed_ticks;
    /** Non-replaceable mailbox requests. */
    uint64_t mandatory_requests;
    /** Replaceable timed frames published. */
    uint64_t cadence_requests;
    /** Requests with deadlines that had passed. */
    uint64_t late;
    /** Duplicate or unclaimed requests coalesced. */
    uint64_t coalesced;
    /** Selected requests replaced before encoding. */
    uint64_t superseded;
    /** Ticks decimated to fit the effective rate. */
    uint64_t rate_limited;
    /** Invalid or stale clock inputs. */
    uint64_t invalid_timing;
    /** Timed requests blocked by in-flight limits. */
    uint64_t lead_blocked;
    /** Frame sections admitted by the host gate. */
    uint64_t admitted;
    /** Native frame submits with positive evidence. */
    uint64_t submitted;
    /** Observed command-buffer commits in frame sections. */
    uint64_t observed_frame_commits;
    /** Submitted frame sections with all observed work finished. */
    uint64_t completed;
    /** Present API calls. */
    uint64_t present_calls;
    /** Actual display count, valid only with its availability bit. */
    uint64_t actual_presentation;
    /** Zero. */
    uint64_t reserved;
} W3DCadenceStatus;

/** Revisioned rendering request. Omitted budget fields must be zero. */
typedef struct W3DRendererProfile {
    /** Size in bytes of this structure. */
    uint32_t size;
    /** W3D_MOBILE_STRUCT_VERSION. */
    uint32_t version;
    /** Requested MSAA count of 1, 2, 4, 8 or 16. */
    uint32_t sample_count;
    /** A W3D_PROFILE_DEPTH_* value. */
    uint32_t depth_format;
    /** W3D_RENDER_FEATURE_* and W3D_PROFILE_FRUSTUM_CULLING bits. */
    uint32_t render_flags;
    /** A W3D_PROFILE_TONE_* value. */
    uint32_t tone_mapping;
    /** A W3D_PROFILE_LIGHTING_* value. */
    uint32_t forward_lighting;
    /** Directional shadow map size, or zero to turn it off. */
    uint32_t shadow_map_size;
    /** Local shadow map size, or zero to turn it off. */
    uint32_t local_shadow_map_size;
    /** Directional cascades, 1 to 4. */
    uint32_t shadow_cascades;
    /** Positive directional shadow distance. */
    float shadow_distance;
    /** Cascade split parameter in [0, 1]. */
    float shadow_split_lambda;
    /** Cascade blend fraction in [0, 0.5]. */
    float shadow_cascade_blend;
    /** Non-negative depth bias in texels. */
    float shadow_depth_bias;
    /** Non-negative normal bias in texels. */
    float shadow_normal_bias;
    /** W3D_PROFILE_BUDGET_* bits for supplied limits. */
    uint32_t budget_flags;
    /** W3D_PROFILE_STREAM_* bits for supplied limits. */
    uint32_t streaming_flags;
    /** Zero. */
    uint32_t reserved;
    /** Logical scene payload and arena cap. */
    uint64_t scene_cpu_bytes;
    /** New ordinary per-frame upload cap. */
    uint64_t ordinary_upload_bytes_per_frame;
    /** New stream staging cap per frame. */
    uint64_t stream_upload_bytes_per_frame;
    /** Logical ordinary GPU cap. The current Apple painter refuses it. */
    uint64_t renderer_gpu_bytes;
    /** Maximum material pipeline entries. */
    uint64_t material_pipelines;
    /** Idle upload arena cap. */
    uint64_t idle_upload_bytes;
    /** Target unpinned stream residency at pressure. */
    uint64_t pressure_stream_gpu_bytes;
    /** Positive target in logical queued upload bytes per frame. */
    uint64_t upload_budget;
    /** Maximum kept dropped-frame upload bytes with retained CPU copies. */
    uint64_t deferred_limit;
} W3DRendererProfile;

/** Device-scoped facts from a current renderer profile observation. */
typedef struct W3DRendererCapabilities {
    /** Size in bytes of this structure. */
    uint32_t size;
    /** W3D_MOBILE_STRUCT_VERSION. */
    uint32_t version;
    /** 1 if a current device observation is available. */
    uint32_t available;
    /** W3D_PROFILE_DEVICE_* device or host capability bits. */
    uint32_t device_flags;
    /** Maximum 2D texture side, in pixels. */
    uint32_t max_texture_dimension_2d;
    /** Zero. */
    uint32_t reserved;
    /** Maximum storage buffer binding size, in bytes. */
    uint64_t max_storage_buffer_binding_size;
} W3DRendererCapabilities;

/** Shadow evidence for a profile frame. */
typedef struct W3DProfileShadowReport {
    /** Configured map extent. */
    uint32_t requested_size;
    /** Recorded map extent, zero without shadow draws. */
    uint32_t recorded_size;
    /** Number of shadow casters counted. */
    uint32_t casters;
    /** Recorded shadow draw calls. */
    uint32_t draw_calls;
    /** A W3D_PROFILE_SHADOW_* value. */
    uint32_t state;
    /** Zero. */
    uint32_t reserved;
} W3DProfileShadowReport;

/** Local lighting route actually recorded. */
typedef struct W3DProfileLightingReport {
    /** A W3D_PROFILE_LIGHTING_* value. */
    uint32_t requested;
    /** A W3D_PROFILE_LIGHTING_* value. */
    uint32_t effective;
    /** A W3D_PROFILE_LIGHTING_FALLBACK_* value. */
    uint32_t fallback;
    /** Registered local lights. */
    uint32_t input_lights;
    /** Local lights selected for shading. */
    uint32_t selected_lights;
    /** Local lights excluded by the selection cap. */
    uint32_t excluded_by_cap;
    /** Local lights rejected by camera selection. */
    uint32_t frustum_culled;
    /** View grid cells. */
    uint32_t view_cells;
    /** Candidate light memberships in the grid. */
    uint32_t view_memberships;
    /** Recorded compute dispatches. */
    uint32_t view_dispatches;
    /** 1 if the view grid bounds were rebuilt. */
    uint32_t view_bounds_rebuilt;
    /** Zero. */
    uint32_t reserved;
    /** Logical size of the view mask. */
    uint64_t view_mask_bytes;
    /** View mask and bounds staged bytes. */
    uint64_t view_upload_bytes;
} W3DProfileLightingReport;

/** Revision-matched profile status. Apple frames are reported through upload admission. */
typedef struct W3DRenderDiagnostics {
    /** Size in bytes of this structure. */
    uint32_t size;
    /** W3D_MOBILE_STRUCT_VERSION. */
    uint32_t version;
    /** W3D_PROFILE_REPORT_* availability and pending bits. */
    uint32_t flags;
    /** A W3D_PROFILE_REFUSAL_* value. */
    uint32_t refusal;
    /** A W3D_PROFILE_FRAME_* value. */
    uint32_t frame_stage;
    /** Reported frame width in pixels. */
    uint32_t width;
    /** Reported frame height in pixels. */
    uint32_t height;
    /** MSAA actually recorded. */
    uint32_t sample_count;
    /** MSAA configured in the renderer. */
    uint32_t configured_sample_count;
    /** A W3D_PROFILE_DEPTH_* value. */
    uint32_t configured_depth_format;
    /** Renderer features and frustum culling configuration. */
    uint32_t configured_render_flags;
    /** A W3D_PROFILE_TONE_* value. */
    uint32_t configured_tone_mapping;
    /** Feature mask requested when the frame was encoded. */
    uint32_t resolved_features;
    /** Feature mask effective in the frame. */
    uint32_t effective_features;
    /** W3DFeatureStatus by W3DRenderFeature bit index. */
    uint32_t feature_status[4];
    /** The frame's W3DFeatureStatus for ambient occlusion. */
    uint32_t ambient_occlusion;
    /** The frame's W3DFeatureStatus for bloom. */
    uint32_t bloom;
    /** The frame's W3DFeatureStatus for tone mapping. */
    uint32_t tone_mapping;
    /** The W3D_PROFILE_LIMIT_* admission failure kind. */
    uint32_t budget_limit;
    /** Zero. */
    uint32_t reserved;
    /** Latest submitted profile revision, or zero. */
    uint64_t requested_revision;
    /** Latest applied revision, or zero. */
    uint64_t applied_revision;
    /** Scene revision of the matching frame. */
    uint64_t scene_revision;
    /** Renderer generation of the matching frame. */
    uint64_t device_generation;
    /** Reported hard budget cap when available. */
    uint64_t budget_cap;
    /** Reported prospective requirement when available. */
    uint64_t budget_required;
    /** Valid only with actual presentation evidence. */
    uint64_t actual_presentation_ns;
    /** Latest profile request. */
    W3DRendererProfile requested;
    /** Directional shadow then local shadow. */
    W3DProfileShadowReport shadows[2];
    /** Recorded local light selection and fallback. */
    W3DProfileLightingReport lighting;
} W3DRenderDiagnostics;

/** Optional post-processing controls paired with one renderer profile request. */
typedef struct W3DPostSettings {
    /** Size in bytes of this structure. */
    uint32_t size;
    /** W3D_MOBILE_STRUCT_VERSION. */
    uint32_t version;
    /** W3D_POST_SETTINGS_BLOOM if bloom parameters are present. */
    uint32_t flags;
    /** W3D_POST_SSAO_* estimator. Activation is separate (w3d_scene_set_ambient_occlusion). */
    uint32_t ssao_resolution;
    /** Maximum bloom levels in 1..=7. */
    uint32_t bloom_max_levels;
    /** Finite, nonnegative linear multiplier. 1 is neutral. */
    float exposure;
    /** Finite and nonnegative. 0 disables bloom work. */
    float bloom_intensity;
    /** Finite, nonnegative brightness threshold. */
    float bloom_threshold;
    /** Finite, nonnegative soft knee. */
    float bloom_knee;
    /** Blur scale in 0.25..=4. All four bloom fields must be zero when absent. */
    float bloom_radius;
    /** Zero. */
    uint32_t reserved;
} W3DPostSettings;

/** One revision-matched snapshot of the profile and post-processing evidence. */
typedef struct W3DPostDiagnostics {
    /** Size in bytes of this structure. */
    uint32_t size;
    /** W3D_MOBILE_STRUCT_VERSION. */
    uint32_t version;
    /** W3D_POST_REPORT_* presence bits. */
    uint32_t flags;
    /** Zero. */
    uint32_t reserved;
    /** Request, refusal, pending state and matching frame from the same snapshot. */
    W3DRenderDiagnostics profile;
    /** Present with W3D_POST_REPORT_REQUESTED. */
    W3DPostSettings requested_post;
    /** Exposure configured at encode, available with W3D_PROFILE_REPORT_FRAME
     *  in profile.flags. See profile.tone_mapping for the frame's tone-mapping status. */
    float configured_exposure;
    /** W3D_POST_SSAO_* recorded estimator, available with W3D_POST_REPORT_AO. */
    uint32_t ao_resolution;
    /** Full-resolution depth, raw estimator and resolved visibility extents in pixels. */
    uint32_t ao_depth_extent[2];
    uint32_t ao_raw_extent[2];
    uint32_t ao_output_extent[2];
    /** First bloom mip extent in pixels and number of mips, with W3D_POST_REPORT_BLOOM. */
    uint32_t bloom_base_extent[2];
    uint32_t bloom_levels;
} W3DPostDiagnostics;

/** A built-in metallic-roughness material. Base colour and emissive are linear. */
typedef struct W3DPbrMaterialDesc {
    /** Size in bytes of this structure. */
    uint32_t size;
    /** W3D_MOBILE_STRUCT_VERSION. */
    uint32_t version;
    /** A W3DBlendMode other than programmable. */
    uint32_t blend;
    /** A W3DCullMode. */
    uint32_t cull;
    /** W3D_TYPED_MATERIAL_* flags. */
    uint32_t flags;
    /** Zero. */
    uint32_t reserved;
    /** Linear RGBA base colour. */
    float base_color[4];
    /** Linear RGB emission. */
    float emissive[3];
    /** Metallic factor in [0, 1]. */
    float metallic;
    /** Perceptual roughness in [0, 1]. */
    float roughness;
    /** Finite normal-map scale. */
    float normal_scale;
    /** Occlusion strength in [0, 1]. */
    float occlusion_strength;
    /** Cutoff in (0, 1] for an opaque alpha mask, otherwise zero. */
    float alpha_cutoff;
    /** Optional base, metallic-roughness, normal and occlusion texture IDs. Zero means absent. */
    W3DTexture textures[4];
    /** Zero. */
    uint64_t reserved_tail[2];
} W3DPbrMaterialDesc;

/** An opaque built-in lit material with alpha testing. */
typedef struct W3DMaskMaterialDesc {
    /** Size in bytes of this structure. */
    uint32_t size;
    /** W3D_MOBILE_STRUCT_VERSION. */
    uint32_t version;
    /** A W3DCullMode. */
    uint32_t cull;
    /** W3D_TYPED_MATERIAL_NO_DEPTH_TEST or W3D_TYPED_MATERIAL_NO_DEPTH_WRITE. */
    uint32_t flags;
    /** Linear RGBA base colour. */
    float base_color[4];
    /** Cutoff in (0, 1]. */
    float alpha_cutoff;
    /** Zero. */
    uint32_t reserved;
    /** Base colour texture ID, or zero. */
    W3DTexture texture;
} W3DMaskMaterialDesc;

/**
 * The additive controls' input and output structures require naturally aligned
 * pointers and initialized `size = sizeof(Type)` and `version =
 * W3D_MOBILE_STRUCT_VERSION` fields. Set reserved input fields to zero.
 * Rejected calls leave output storage untouched. The UI-thread rules of the
 * corresponding legacy functions apply.
 */

/** Reads process-wide pacing state. Availability is returned in flags. */
W3DStatus w3d_host_cadence_status(W3DCadenceStatus *out_status);

/** Same view ownership rules and W3DTick output as w3d_engine_tick. */
W3DStatus w3d_engine_tick_timed(W3DEngine engine, void *layer, const W3DViewState *view,
                                const W3DCadenceTick *cadence, W3DTick *out_tick);

/** Queues a profile transaction. The output revision identifies its diagnostics. */
W3DStatus w3d_engine_set_renderer_profile(W3DEngine engine, const W3DRendererProfile *profile,
                                          uint64_t *out_revision);
/** Queues a profile with explicit post settings. Ambient occlusion activation is separate.
 *  A later plain profile restores Apple post defaults after an explicit post request.
 *  Refused profiles keep the previous settings. All pointers must be naturally aligned. */
W3DStatus w3d_engine_set_renderer_profile_with_post(W3DEngine engine,
                                                    const W3DRendererProfile *profile,
                                                    const W3DPostSettings *post,
                                                    uint64_t *out_revision);
/** Reads one coherent profile and recorded post work snapshot through upload admission. */
W3DStatus w3d_engine_post_diagnostics(W3DEngine engine, W3DPostDiagnostics *out);
/** Reads current profile device facts. Not yet observed means available is zero. */
W3DStatus w3d_engine_renderer_capabilities(W3DEngine engine, W3DRendererCapabilities *out_caps);
/** Reads the current request and matching frame or typed refusal. */
W3DStatus w3d_engine_render_diagnostics(W3DEngine engine, W3DRenderDiagnostics *out_report);

/** Creates a validated built-in PBR material. No raw uniform bytes are accepted. */
W3DStatus w3d_material_create_pbr(W3DEngine engine, const W3DPbrMaterialDesc *desc,
                                   W3DMaterial *out_material);
/** Creates an opaque, alpha-tested Standard material. */
W3DStatus w3d_material_create_mask(W3DEngine engine, const W3DMaskMaterialDesc *desc,
                                    W3DMaterial *out_material);
/** Controls shadow casting for a node. casts must be 0 or 1. */
W3DStatus w3d_node_set_casts_shadows(W3DEngine engine, W3DNode node, uint8_t casts);


/**
 * Reads the lifecycle counters. Returns W3D_STATUS_REFUSED if none have been published yet.
 */
W3DStatus w3d_host_diagnostics(W3DDiagnostics *out);

/** The host clock in nanoseconds (monotonic; the time base of every *_ns field). Any thread. */
uint64_t w3d_host_now_ns(void);

/* ------------------------------------------------------------------------------------------
 * Engine
 * ---------------------------------------------------------------------------------------- */

/** Creates an engine with an empty scene. `config` may be null. */
W3DStatus w3d_engine_create(const W3DEngineConfig *config, W3DEngine *out_engine);

/**
 * Destroys an engine and every resource it owns. Returns W3D_STATUS_REFUSED while a surface
 * of this engine exists that w3d_surface_destroy has not retired yet.
 */
W3DStatus w3d_engine_destroy(W3DEngine engine);

/**
 * Drives the engine once per display refresh.
 *
 * `layer` is the CAMetalLayer of the hosting view (a `CAMetalLayer *` passed as `void *`); it
 * must be valid for the duration of the call, and may be null when the view has no layer to
 * offer. When the conditions hold (application settled, view shown, nothing detaching) the
 * tick opens a surface on the layer and retains the layer; `out_tick->opened` then names it.
 * The caller must keep the view alive until w3d_surface_destroy retires that surface, and
 * must never change the layer's drawable size itself.
 *
 * One live surface per process. The live surface belongs to the engine whose tick opened it,
 * on that layer; only ticks of that engine with that layer post its size and visibility (a
 * hidden, window-less or zero-sized view of the owner stops its drawing). Any other tick (of
 * another engine, or of the owner with another layer or a null one) never changes the live
 * surface's size, visibility or engine, retains nothing and opens nothing, whatever its view:
 * its `refusal` is W3D_REFUSAL_ALREADY_OPEN (or, while no epoch is open, W3D_REFUSAL_HALTED if
 * the host is halted and W3D_REFUSAL_DETACHING while the live surface is being detached). For
 * another engine it also returns `out_tick->surface` 0, `state` W3D_SURFACE_STATE_NONE and
 * `wants_tick` true: that engine should keep ticking, or tick again later; once
 * w3d_surface_destroy has retired the live surface, its next tick can open a surface of its
 * own. (The owner's own ticks without its layer, for example while its detached surface is
 * being retired, still report its surface and state.)
 *
 * The view's size, when its width and height are not zero, is also recorded for this engine's
 * screen-space functions (w3d_orbit_pan, w3d_camera_screen_ray, w3d_orbit_frame_sphere),
 * whether or not this engine owns the live surface.
 *
 * Returns W3D_STATUS_UNSUPPORTED on platforms without CAMetalLayer.
 */
W3DStatus w3d_engine_tick(W3DEngine engine, void *layer, const W3DViewState *view,
                          W3DTick *out_tick);

/**
 * Asks for one more frame of this engine's view. Scene changes do this automatically. On
 * demand it is drawn at once; in continuous mode by the next tick's frame (see
 * W3D_RENDER_MODE_CONTINUOUS). Nothing is drawn for an engine without a view.
 */
W3DStatus w3d_engine_request_frame(W3DEngine engine);

/**
 * Starts detaching a surface: closes GPU submission first, then lets the render thread drop
 * the surface once all of its GPU work has completed. Returns immediately. This must be the
 * first statement of the handler that learns the view left its window. A stale handle is
 * ignored and returns W3D_STATUS_INVALID_HANDLE.
 */
W3DStatus w3d_surface_detach(W3DSurface surface);

/**
 * Retires a detached surface and releases its layer on the calling (UI) thread. Until the
 * render thread has dropped the surface the result is W3D_DESTROY_REFUSED: keep ticking and
 * call again. `out_result` is written whenever the call returns W3D_STATUS_OK.
 */
W3DStatus w3d_surface_destroy(W3DSurface surface, W3DDestroyResult *out_result);

/** Reads the engine's counters. */
W3DStatus w3d_engine_stats(W3DEngine engine, W3DEngineStats *out);

/**
 * Turns the optional passes of the engine's renderer on and off, from the next frame on:
 * `features` is a mask of W3DRenderFeature values, 0 for none (the default). The scene is kept;
 * attachments and pipelines are made again as needed. W3D_STATUS_INVALID_ARGUMENT for an
 * unknown bit. A feature the build or the device cannot run is accepted and ignored: its counter
 * in W3DRenderStats stays 0, and w3d_engine_effective_render_features says why.
 */
W3DStatus w3d_engine_set_render_features(W3DEngine engine, uint32_t features);

/** Reads the engine's optional pass counters and upload telemetry, plus frame timings for the
 *  current surface's engine. */
W3DStatus w3d_engine_render_stats(W3DEngine engine, W3DRenderStats *out);

/**
 * Reads which render features the engine's most recent frame ran, and for each requested one
 * that it did not run, why (W3DRenderFeatureReport). Returns W3D_STATUS_OK with a filled report
 * also while `pending` is 1.
 *
 * The report is cleared when the render thread applies new render settings, a renderer profile,
 * native hooks or a new device, when it removes native hooks that failed, and when it gives up the writes of
 * dropped frames and starts its renderer over; it is filled again by the next frame it encodes
 * (a frame that fails otherwise keeps the report of the last one encoded). While it is cleared,
 * `pending` is 1, and
 * `frame`, `resolved`, `effective` and `sample_count` are 0 and every status is OFF except what
 * needs no device: UNSUPPORTED_BUILD for order-independent transparency without
 * W3D_CAPABILITY_ORDER_INDEPENDENT_TRANSPARENCY, and NO_DEPTH_BUFFER for the other three
 * features requested without a depth buffer. A previously encoded report remains visible until
 * application of the new settings. For example, a tone-mapping-only change may still show the
 * old status with `pending` 0. Scene ambient occlusion updates from the next encoded frame.
 * Use w3d_engine_render_diagnostics or w3d_engine_post_diagnostics for revision-based pending,
 * refusal and upload admission.
 */
W3DStatus w3d_engine_effective_render_features(W3DEngine engine, W3DRenderFeatureReport *out);

/**
 * Removes the oldest queued render-thread error of this engine and copies its message into
 * `buf` (NUL-terminated, truncated if needed). `*out_len` receives the full length, or 0 if
 * no error is queued.
 */
W3DStatus w3d_engine_poll_error(W3DEngine engine, char *buf, size_t cap, size_t *out_len);

/* ------------------------------------------------------------------------------------------
 * Scene resources
 * ---------------------------------------------------------------------------------------- */

/**
 * Validates WGSL source (`wgsl_len` initialized bytes of UTF-8, no terminator needed) and
 * registers it.
 * Validation happens before the call returns: W3D_STATUS_SHADER_ERROR carries the diagnostic.
 * `name` is a NUL-terminated label used in messages; it may be null.
 */
W3DStatus w3d_shader_create(W3DEngine engine, const char *name, const char *wgsl, size_t wgsl_len,
                            W3DShader *out_shader);
/**
 * Experimental: like w3d_shader_create, but the fragment stage is Metal Shading Language
 * (`msl_len` bytes of UTF-8), passed to Metal unchecked. The WGSL gives the vertex stage and the
 * interface; its fragment entry point, if any, is ignored. The MSL must define
 * `fragment ... fs_main(...)` with `[[stage_in]]` members named `[[user(locN)]]` after the WGSL
 * vertex outputs; it may read the target's current colour as `float4 dst [[color(0)]]`
 * (programmable blending, with W3D_BLEND_MODE_PROGRAMMABLE). Fragment resources: `buffer(0)`
 * frame globals, `buffer(1)` material parameters, `texture(i)`/`sampler(i)` material texture
 * slot i, `buffer(2 + i)` storage buffer i (all one higher if the WGSL declares
 * `var<immediate>`, whose block is then `buffer(0)`).
 *
 * Safety contract (the same in the Rust and Swift APIs):
 *  - MSL that Metal fails to compile is not a breach of it: the failure is queued for
 *    w3d_engine_poll_error (without Metal's diagnostic) and materials using the shader are not
 *    drawn;
 *  - the caller guarantees that the fragment entry point matches the WGSL vertex outputs and
 *    the engine's resource slots above, that every resource access stays within what is bound
 *    (no out-of-range buffer, texture or threadgroup access), and that the source is trusted:
 *    it runs as native GPU code, unchecked. Breaking this can produce garbage, GPU errors or
 *    reads of other memory.
 * After the argument and queue checks, returns W3D_STATUS_UNSUPPORTED with nothing registered
 * unless the library has W3D_CAPABILITY_MSL_FRAGMENT. That capability requires the
 * experimental-metal feature and an Apple platform outside the iOS simulator.
 */
W3DStatus w3d_shader_create_with_msl_fragment(W3DEngine engine, const char *name, const char *wgsl,
                                              size_t wgsl_len, const char *msl, size_t msl_len,
                                              W3DShader *out_shader);
W3DStatus w3d_shader_destroy(W3DEngine engine, W3DShader shader);

/** Creates a mesh from interleaved vertices with an arbitrary layout. */
W3DStatus w3d_mesh_create(W3DEngine engine, const W3DMeshDesc *desc, W3DMesh *out_mesh);

/**
 * Creates a mesh in the standard layout. `indices` are 32-bit and may be null. Triangle list.
 */
W3DStatus w3d_mesh_create_standard(W3DEngine engine, const W3DStandardVertex *vertices,
                                   uint32_t vertex_count, const uint32_t *indices,
                                   uint32_t index_count, W3DMeshUsage usage, W3DMesh *out_mesh);

/**
 * Creates a static triangle-list mesh for the built-in Unlit shader. The mesh cannot be updated.
 * A node based on this mesh may use only built-in Unlit materials. A restricted mesh may appear
 * as a level of detail only on a node based on a restricted mesh.
 *
 * `standard_vertices` contains tightly packed, native-endian 48-byte W3DStandardVertex data.
 * `vertex_bytes` must be a positive multiple of 48. All floats must be finite. `indices` are
 * native-endian uint32_t values and must be null exactly when `index_count` is zero. The vertex
 * and index arrays are each limited to 256 MiB. Keep the source asset if it will also be used by
 * a shader that needs normals. The library packs directly from the input into its own vertex
 * buffer, dropping normals and omitting UVs and colours when every vertex has the built-in
 * defaults (positive zero UVs and RGBA of 1).
 *
 * Inputs must each be readable within one live allocation, fully initialized and unchanged
 * for the call. Outputs must both be non-null and writable, with no overlap with each other
 * or either input. No alignment is required for these pointers. On success the library writes
 * the mesh handle and the packed stride (12, 20, 28 or 36 bytes). On failure both outputs
 * are left untouched. The library does not retain caller memory.
 */
W3DStatus w3d_mesh_create_static_unlit(W3DEngine engine, const void *standard_vertices,
                                      size_t vertex_bytes, const uint32_t *indices,
                                      uint32_t index_count, W3DMesh *out_mesh,
                                      uint32_t *out_stride);

/**
 * Creates a procedural mesh in the standard layout. `params` points to `param_count` floats
 * whose meaning depends on `kind`; missing parameters take sensible defaults.
 */
W3DStatus w3d_mesh_create_primitive(W3DEngine engine, W3DPrimitive kind, const float *params,
                                    uint32_t param_count, W3DMesh *out_mesh);

/**
 * Overwrites vertices of a DYNAMIC mesh, starting at vertex `first_vertex`. `len` must be a
 * multiple of the mesh's vertex stride and stay inside the mesh. Every byte initialized
 * (padding included; see Ownership).
 */
W3DStatus w3d_mesh_update_vertices(W3DEngine engine, W3DMesh mesh, uint32_t first_vertex,
                                   const void *bytes, size_t len);
W3DStatus w3d_mesh_destroy(W3DEngine engine, W3DMesh mesh);

W3DStatus w3d_texture_create(W3DEngine engine, const W3DTextureDesc *desc,
                             W3DTexture *out_texture);
W3DStatus w3d_texture_destroy(W3DEngine engine, W3DTexture texture);

/**
 * Creates an application storage buffer. The engine never interprets its contents; a custom
 * shader reads it as `var<storage, read>` in bind group 2. `len` must be a non-zero multiple
 * of 4. Every byte initialized (padding included; see Ownership).
 */
W3DStatus w3d_buffer_create(W3DEngine engine, const void *bytes, size_t len,
                            W3DBuffer *out_buffer);
/** Overwrites part of a buffer. `offset` and `len` must be multiples of 4. Every byte of `bytes`
 *  initialized (see Ownership). */
W3DStatus w3d_buffer_update(W3DEngine engine, W3DBuffer buffer, size_t offset, const void *bytes,
                            size_t len);
W3DStatus w3d_buffer_destroy(W3DEngine engine, W3DBuffer buffer);

W3DStatus w3d_material_create(W3DEngine engine, const W3DMaterialDesc *desc,
                              W3DMaterial *out_material);
/** Built-in materials: replaces the base colour (linear RGBA). */
W3DStatus w3d_material_set_color(W3DEngine engine, W3DMaterial material, const float rgba[4]);
/** Custom materials: replaces the uniform block. Same size and initialization rules as at
 *  creation. */
W3DStatus w3d_material_set_params(W3DEngine engine, W3DMaterial material, const void *params,
                                  size_t params_len);
W3DStatus w3d_material_destroy(W3DEngine engine, W3DMaterial material);

/**
 * Creates a node that draws `mesh` with `material`. `transform` is a column-major model
 * matrix; null means identity.
 */
W3DStatus w3d_node_create(W3DEngine engine, W3DMesh mesh, W3DMaterial material,
                          const float transform[16], W3DNode *out_node);
W3DStatus w3d_node_set_transform(W3DEngine engine, W3DNode node, const float transform[16]);
W3DStatus w3d_node_set_tint(W3DEngine engine, W3DNode node, const float rgba[4]);
/**
 * Shows or hides the node. `visible` is declared as C `bool`; the library receives it as one
 * byte (`uint8_t`) and reads any non-zero value as true. This is the same thing on Apple
 * platforms, where `bool` is passed as one byte; a port to a calling convention that passes
 * `bool` differently must check it.
 */
W3DStatus w3d_node_set_visible(W3DEngine engine, W3DNode node, bool visible);
W3DStatus w3d_node_set_material(W3DEngine engine, W3DNode node, W3DMaterial material);
/**
 * Draws the node's mesh once per instance. `count` 0 (with any `instances`) returns the node
 * to a single, non-instanced draw.
 */
W3DStatus w3d_node_set_instances(W3DEngine engine, W3DNode node, const W3DInstance *instances,
                                 uint32_t count);
/**
 * Sets the bytes the node's shader reads from its `var<immediate>` block when the node is drawn
 * (4 to 256, a multiple of 4; bytes past them read as zero). `len` 0 (with any `bytes`) clears
 * them. A node whose bytes are longer than its shader's block is not drawn. Needs
 * W3DHostConfig.immediate_size. Every byte initialized (padding included; see Ownership).
 */
W3DStatus w3d_node_set_immediates(W3DEngine engine, W3DNode node, const void *bytes, size_t len);
/**
 * Gives the node coarser levels of detail: `level_count` levels (at most 64) whose distances are
 * positive, finite and strictly increasing, each drawing its mesh instead of the node's own from
 * that camera distance on, and a distance from which the node is hidden (`cull_distance`, beyond
 * the last level's; 0 never hides it). `level_count` 0 with `cull_distance` 0 removes them. The
 * distance is measured from the camera to the centre of the node's bounds (its origin for
 * instanced nodes and dynamic meshes) and divided by the scene's level-of-detail bias
 * (w3d_scene_set_lod_bias). A node returns to a finer level only once it is closer than the
 * boundary by the `hysteresis` fraction, 0 to 0.5 (0.05 is the renderer's default), so a camera
 * moving around a boundary does not make the mesh flicker. The material, transform, tint and
 * instances stay the node's. A level whose mesh is destroyed later leaves the node undrawn while
 * that level is chosen.
 */
W3DStatus w3d_node_set_lod(W3DEngine engine, W3DNode node, const W3DLodLevel *levels,
                           uint32_t level_count, float cull_distance, float hysteresis);
W3DStatus w3d_node_destroy(W3DEngine engine, W3DNode node);

/* ------------------------------------------------------------------------------------------
 * Camera, lights, background
 * ---------------------------------------------------------------------------------------- */

/** Perspective projection. `fov_y` is the vertical field of view in radians. */
W3DStatus w3d_camera_set_perspective(W3DEngine engine, float fov_y, float near_plane,
                                     float far_plane);
/** Orthographic projection. `height` is the visible vertical extent in world units. */
W3DStatus w3d_camera_set_orthographic(W3DEngine engine, float height, float near_plane,
                                      float far_plane);
/** Places the camera directly. Leaves the orbit controller unchanged. */
W3DStatus w3d_camera_look_at(W3DEngine engine, const float eye[3], const float target[3],
                             const float up[3]);

/** Sets the orbit controller and applies it to the camera. */
W3DStatus w3d_orbit_set(W3DEngine engine, const float target[3], float distance, float yaw,
                        float pitch);
/** Limits for the orbit controller. */
W3DStatus w3d_orbit_set_limits(W3DEngine engine, float min_distance, float max_distance,
                               float min_pitch, float max_pitch);
/** Rotates around the target by the given angles and applies the result to the camera. */
W3DStatus w3d_orbit_rotate(W3DEngine engine, float delta_yaw, float delta_pitch);
/**
 * Moves the target so that it follows a drag of the given number of pixels on screen, using
 * the view size of this engine's most recent tick that had one. Returns W3D_STATUS_REFUSED,
 * changing nothing, until a w3d_engine_tick of this engine has seen a view with a non-zero
 * width and height.
 */
W3DStatus w3d_orbit_pan(W3DEngine engine, float delta_x_px, float delta_y_px);
/** Zooms by a factor: above 1 moves closer. */
W3DStatus w3d_orbit_zoom(W3DEngine engine, float factor);
/**
 * Frames a sphere so that it fills the view, once (a later resize does not frame it again).
 * The aspect ratio (width / height) used is that of the view size of this engine's most
 * recent tick that had one; before any w3d_engine_tick of this engine has seen a view with a
 * non-zero width and height it is 1, as for a square view (call it again after the first
 * tick to frame for the real view). Never refused for want of a view size. The projection's
 * aspect ratio itself always follows the view: every frame is drawn with the drawable's size.
 */
W3DStatus w3d_orbit_frame_sphere(W3DEngine engine, const float center[3], float radius);

/**
 * Computes the world-space ray through a pixel of the view, with the view size of this
 * engine's most recent tick that had one (so after a rotation or resize, the next tick's).
 * Writes the origin and the unit direction. Returns W3D_STATUS_REFUSED, writing nothing,
 * until a w3d_engine_tick of this engine has seen a view with a non-zero width and height.
 */
W3DStatus w3d_camera_screen_ray(W3DEngine engine, float x_px, float y_px, float out_origin[3],
                                float out_direction[3]);

/** `direction` is the direction the light travels. `color` is linear RGB. */
W3DStatus w3d_light_set_directional(W3DEngine engine, const float direction[3],
                                    const float color[3], float intensity);
W3DStatus w3d_light_set_ambient(W3DEngine engine, const float color[3], float intensity);
/**
 * Adds a local (point or spot) light to the scene and writes its handle. The description is
 * checked before anything is queued: W3D_STATUS_INVALID_ARGUMENT for an unknown kind, a
 * non-finite position, a negative or non-finite colour or intensity, a range that is not
 * positive and finite, or (spot lights) a zero or non-finite direction or angles outside
 * 0 <= inner_angle <= outer_angle <= pi/2. Any number of lights may be added; each frame shades
 * with the 16 nearest of those whose range reaches the view, or up to 256 with
 * W3D_RENDER_FEATURE_TILED_LIGHTING (W3DRenderStats.local_lights counts them). Local lights cast
 * no shadows through the C ABI. The built-in lit shader and custom shaders that use the
 * prelude's light functions are lit by them.
 */
W3DStatus w3d_light_create(W3DEngine engine, const W3DLightDesc *desc, W3DLight *out_light);
/** Replaces a local light, with the checks of w3d_light_create (it may change kind). */
W3DStatus w3d_light_update(W3DEngine engine, W3DLight light, const W3DLightDesc *desc);
/** Removes a local light. */
W3DStatus w3d_light_destroy(W3DEngine engine, W3DLight light);
/** Linear RGBA. */
W3DStatus w3d_scene_set_clear_color(W3DEngine engine, const float rgba[4]);
/**
 * Screen-space ambient occlusion, which darkens ambient light where surfaces are close to each
 * other. `intensity` 0 turns it off (the default); otherwise `radius` (world units within which
 * surfaces occlude each other) > 0, `intensity` up to 4 (1 is the reference strength) and `bias`
 * (how far a surface must rise above the tangent plane to occlude; 0.02 is typical) >= 0, all
 * finite. It runs the depth prepass and needs the depth buffer; the built-in lit shader applies
 * it.
 */
W3DStatus w3d_scene_set_ambient_occlusion(W3DEngine engine, float radius, float intensity,
                                          float bias);
/**
 * The scene's level-of-detail bias: the camera's distance to each node is divided by it before
 * the node's level of detail is chosen, so 2 keeps finer levels twice as far away and 0.5
 * switches to coarser ones at half the distance. Positive and finite; 1 by default.
 */
W3DStatus w3d_scene_set_lod_bias(W3DEngine engine, float bias);

/* ------------------------------------------------------------------------------------------
 * Native Metal (experimental)
 * ---------------------------------------------------------------------------------------- */

/**
 * Installs native Metal hooks (see W3DNativeHooks); null removes them. The structure is copied.
 * Hooks replaced or removed receive release. A failing stage removes its hooks. A call that
 * fails installs nothing and never calls the new hooks' release.
 * W3D_STATUS_INVALID_ARGUMENT if stages or encode is null; W3D_STATUS_UNSUPPORTED unless the
 * library has W3D_CAPABILITY_NATIVE_METAL (off Apple platforms, or built without the
 * experimental-metal feature).
 */
W3DStatus w3d_engine_set_native_hooks(W3DEngine engine, const W3DNativeHooks *hooks);

/*
 * The encoders of a pass. Render thread only, inside the encode callback that received `pass`;
 * any other pass, thread or time gets null. Each returns an encoder borrowed until the next one
 * is asked for or encode returns, and ends the encoder returned before; the engine ends the last.
 * `pass` is an opaque token that names one encode call (a pass from an earlier call is refused,
 * whatever its value); never dereference it. These functions return no status: they answer null
 * for every refusal, also without W3D_CAPABILITY_NATIVE_METAL, and if they ever panicked. The
 * encoder still open when encode returns, true or false, is ended by the engine.
 */

/** id<MTLRenderCommandEncoder> for `descriptor` (an MTLRenderPassDescriptor *); null if it is
 *  not one or Metal refused. */
void *w3d_native_pass_render_encoder(void *pass, void *descriptor);
/** id<MTLComputeCommandEncoder>. */
void *w3d_native_pass_compute_encoder(void *pass);
/** id<MTLBlitCommandEncoder>. */
void *w3d_native_pass_blit_encoder(void *pass);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* W3D_ENGINE_H */
