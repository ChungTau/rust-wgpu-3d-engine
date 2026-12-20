# Architecture

The engine is a stack of small layers. Each layer depends only on the ones below it, and each is usable without the ones above.

```
 Swift package            native Apple applications
      |
 engine-ffi               C ABI (w3d_*), header include/w3d_engine.h
      |
 engine-ios               threaded CAMetalLayer host: render thread, admission gate,
      |                   observed Metal queue, Painter trait, scene painter
      |
 engine-render            Scene, Renderer, UploadQueue, Material, hooks, Engine
      |
 engine-core              math, camera, geometry data, images, frame scheduling
```

Dependencies in the manifests: `engine-render` depends on `engine-core`; `engine-ios` on `engine-core` and `engine-render` (plus wgpu, Metal and Objective-C bindings on Apple targets); `engine-ffi` on all three; the examples on `engine-core` and `engine-render`. The Swift package and the C ABI are covered in [swift-integration.md](swift-integration.md); this document only describes how they fit.

## engine-core

Platform-independent and GPU-free, with `#![forbid(unsafe_code)]`. It contains everything a renderer needs that does not touch a device: `Transform`, `Aabb`, `BoundingSphere`, `Ray`, the coordinate conventions and conversions, `Camera` and `Projection`, `OrbitController`, `Color`, lights, `VertexLayout`, `MeshData`, `MeshBuilder`, primitives, `ImageData`, the `ModelLoader` trait (and `GltfLoader` behind the `gltf` feature) and `FrameScheduler`.

`FrameScheduler` is pure logic: given a mode (continuous or on-demand), optional pacing, a pause flag and requested frames, it answers "render now?" from a caller-supplied time. It has no clock. In on-demand mode an unchanged scene yields `SkipIdle` forever.

## engine-render

### Scene and renderer

`Scene` is a CPU-only description of what to draw: meshes, textures, shaders, storage buffers, materials, nodes, a camera, an ambient and a directional light, local point and spot lights, a clear colour, and the environment, shadow, bloom, ambient-occlusion and exposure settings. It is `Send`, never touches a device, and can be built or edited on any thread before a device exists. The one exception is a material's raw bind group (`RawBindGroup`): the application builds it on a device, the scene holds it, and after a device recovery the application must build and assign a new one (`Engine::device_generation` counts recoveries); the renderer re-creates everything else from the scene. Every resource is addressed by a generational handle (`MeshHandle`, `TextureHandle`, ...). Handles are scene-local: a handle of one scene given to another is not detected and may name a different live resource there. Applications with several scenes keep each handle with its scene, or carry it as a `Scoped<H>` (`Scene::scoped`), which `Scene::resolve` refuses in any other scene with `SceneError::ForeignHandle`. Every change bumps `Scene::revision`, which drives on-demand rendering; setters given a value equal to the current one change nothing and leave it alone (the `_mut` accessors always bump it).

`Renderer` realises a scene on a device. It keeps GPU mirrors of scene resources keyed by slot and generation, creates them lazily on encode, and checks per-resource revisions before uploading a dirty byte range. A mirror that missed an edit catches up from the full CPU copy when available. Because the scene owns the CPU copies, the whole GPU state can be dropped and rebuilt on a new device. See [resource-lifecycle.md](resource-lifecycle.md).

`Engine` is the batteries-included owner of a `GpuContext`, a `Renderer`, a `Scene`, an `UploadQueue`, a `FrameScheduler` and either a `RenderSurface` or an internal offscreen target. Applications that must control submission themselves (a host with lifecycle rules, an existing render loop) use `Renderer` and `UploadQueue` directly.

### Paged meshes

An opt-in [paged pack](geometry-streaming.md) changes where a static mesh lives. The scene keeps its layout, bounds and authored placements. Each renderer owns a separate set of resident pages. A page contains interleaved vertices followed by 32-bit indices. The renderer binds both ranges of the same immutable buffer and can draw adjacent meshlets in one indexed call. Ordinary meshes continue to use the scene's CPU data and GPU mirrors.

The renderer records from a snapshot of the selected pages, called a cut. A cut covers the mesh exactly once. A submitted parent remains available until all required siblings have passed validation and their uploads have been submitted. Repeated placements share the mesh and cut in that renderer. The selection can change between recordings. Already recorded work keeps its [page leases](resource-lifecycle.md#streamed-pages) until completion.

### Draw selection and shading

The optional [cluster path](gpu-driven-rendering.md) makes a table of placements, meshlets and material bindings for the selected pages. GPU culling writes one indexed indirect command per candidate. An invisible meshlet keeps its slot with zero instances. The CPU reference and direct drawing use the same placement order.

The [visibility buffer](visibility-buffer.md) can consume this order independently of how the renderer selects draws. An integer attachment identifies the winning draw slot and triangle. A second pass uses those identifiers, the recorded depth, the original page buffers and the current texture binding to reconstruct and shade the surface. A compatibility check covers the entire frame before either pass is registered. Both passes share the existing upload and submission rules.

### The encode/upload split

`Renderer::encode(device, scene, target, hooks, uploads)` records the frame into a command buffer and returns it, unsubmitted, as an `EncodedFrame`. It never touches a `wgpu::Queue`. Every buffer and texture write the frame needs (new or changed meshes and textures, material parameters, instance data, frame globals, writes made by hooks) is staged in an `UploadQueue`. The caller then performs, in this order:

1. `uploads.flush(queue)`: perform all staged writes;
2. `queue.submit([encoded.commands])`;
3. present, if rendering to a surface.

Why the split exists: on some platforms, submitting or presenting at the wrong time is not just a bug but a fault. iOS can terminate a process, or error its GPU work, if it submits after entering the background. A host therefore needs to put a single gate in front of every queue operation. If the renderer wrote to the queue while encoding, that gate would have to wrap the whole of the renderer. With the split, the host encodes freely (encoding touches only the device) and takes its admission only around `flush` and `submit`. `engine-ios` does exactly this.

The rule is enforced by tests rather than by convention: source-scan tests in `engine-render` walk `src/` recursively (covering directory modules such as `renderer/` and `scene/`) and fail if any file other than `upload.rs`, `engine.rs`, `offscreen.rs`, `context.rs` and `timing.rs` contains a queue write, submit, present, buffer mapping or poll, and a second one fails if the `renderer`, `hooks`, `ext`, `pipeline`, `target` or `postfx` modules name `wgpu::Queue`. A third test forbids `unwrap`, `expect`, `panic!` and similar shortcuts in library code. A fourth checks that the restricted extension surface (every source under `ext/`, plus `hooks.rs`, `postfx.rs` and `material.rs`) names no wgpu object in a public signature or field outside its `// trusted:` sections ([extension tiers](#extension-tiers)), and a fifth that the lockfile resolves the wgpu that boundary was audited against ([wgpu upgrade checklist](#wgpu-upgrade-checklist)). In addition, `engine-ios` scans every render-thread module of `engine-render` (including `ext`) recursively against the same queue and blocking rules, and its own painter surface (`painter.rs`, `queue.rs`, `painters.rs`) for wgpu objects.

Related rules:

- Each frame's staged writes form a *batch*, whose ticket the renderer keeps. A batch is completed explicitly: flushed (`UploadQueue::flush`), handed to a later queue (`UploadQueue::defer_into`) or discarded (`UploadQueue::discard`, or dropping the queue). The renderer reads the tickets before its next frame instead of guessing from which queue it is given.
- Encoding again while the last frame's batch is unresolved returns `RenderError::PendingUploads`, with the same queue (its writes would be overwritten) or another one (they would be left behind).
- If a frame is abandoned or `encode` fails, discard its uploads. The next encode re-creates only what the discarded writes created or updated (and the renderer's own per-device state, such as material bind groups and the environment), and gives back to the scene the CPU copies it had released after that upload, so nothing references data that was never written and nothing released is lost.
- `UploadQueue::defer_into` moves an unflushed frame's writes to a later queue, so a host that drops a frame (for example, because the app resigned) does not lose them. The renderer counts deferred writes as on their way; should the later queue be discarded or dropped instead, the rule above applies.

### Shaders are validated on the CPU

`Scene::add_shader` parses and validates WGSL with naga on the calling thread, reflects the vertex inputs and bindings, and checks them against the engine's interface (below). Invalid WGSL becomes a `ShaderError` at registration. Nothing invalid reaches the driver, and the check works without a GPU.

### Bind-group and vertex-buffer contract

Application material shaders use the following interface. `shaders/unlit.wgsl`, `shaders/standard.wgsl`, `shaders/pbr.wgsl` and the custom-shader prelude (`shaders/prelude.wgsl`, exported as `engine_render::shader::SHADER_PRELUDE`) share its declarations.

| Group | Binding | Content |
|---|---|---|
| 0 | 0 | `FrameGlobals` uniform, engine-owned, bound for every pass: view-projection, view and inverse view-projection matrices, camera position, viewport size, ambient, directional and local lights, shadow and light-grid data, time, frame counter, and a flag telling the shader to sRGB-encode its output. |
| 1 | 0 | Material parameter block (`Material::params`, a multiple of 16 bytes, at most 256). |
| 1 | `1 + 2i` | `texture_2d<f32>` for slot `i` (0..=3); a 1x1 white texture when the slot is empty. |
| 1 | `2 + 2i` | Filtering sampler for slot `i`. |
| 2 | `i` | Application storage buffer `i` (read-only, up to four), or an application-built bind group. |
| 3 | 0..=8 | Engine-owned lighting resources: directional and local shadow maps, the environment, ambient occlusion and the light grid. See [custom-rendering.md](custom-rendering.md) for each binding. |

[Cooked textures](texture-streaming.md) use private built-in variants when the material needs a two-channel normal, a standalone data preview or an emissive map. The emissive variant adds group 1 bindings 9 and 10 for its texture and sampler. The four application texture slots stay unchanged. A resident mip change replaces the sampled view and invalidates the affected material binding. The recorded pass keeps the old view alive until its last GPU read completes.

| Vertex buffer | Step | Locations | Content |
|---|---|---|---|
| 0 | vertex | `0..=10` | The mesh. Standard locations: 0 position, 1 normal, 2 uv0, 3 colour0, 4 tangent. Locations 5..=10 are free for application attributes. |
| 1 | instance | `11..=14`, `15` | Four `vec4<f32>` columns of the world-from-object matrix, then the linear RGBA tint. |

Shader inputs that a mesh does not provide read constant defaults supplied by an engine-owned vertex buffer: normal `(0, 0, 1)`, colour `(1, 1, 1, 1)`, everything else 0. Mesh attributes using locations 11..=15 are rejected when the mesh is added (`SceneError::ReservedLocation`). The entry points are `vs_main` and `fs_main` (or the only entry point of that stage).

### Frame flow

`Engine::render_frame(now)` does the following:

1. Return `DeviceLost` if the device is lost. If the scene revision differs from the last rendered one, request a frame.
2. Ask the `FrameScheduler`. On-demand with nothing pending, paused, too soon for the pacing cap, or a streamed frame slot still in use: skip, touching nothing on the GPU. A zero-sized target is skipped too.
3. Set the scene time from `now` (which is what shaders see as the frame time) and, for a surface, acquire the next texture (an outdated or lost surface is reconfigured and retried; a timeout or an occluded window skips the frame and keeps the request).
4. `Renderer::encode`:
   - validate the target size against the device limit;
   - create or update GPU mirrors of changed scene resources, staging their bytes;
   - (re)create the transient MSAA, depth and optional intermediate attachments if the size, format or sample count changed;
   - build the draw list from visible nodes, resolving pipelines (cached; created on first use); sort and merge it (opaque by pipeline, material, mesh; blended back to front, after the opaque draws);
   - stage the instance records for all draws in one buffer, and the frame globals;
   - run `FrameHooks::before_main_pass`, the main render pass, then `FrameHooks::after_main_pass`; each [frame stage](custom-rendering.md#frame-stages) the hooks name is recorded into a command encoder of its own, splitting the frame into several command buffers.
5. `UploadQueue::flush`, one `queue.submit` of the frame's command buffers in order, present. If encoding failed, discard the staged writes.
6. Report `FrameOutcome::Rendered(RenderStats)` or `Skipped(SkipReason)`. `RenderStats` includes the CPU time of `encode` (`encode_time`) and of the flush and submit (`submit_time`). It is distinct from `engine_core::FrameStats`, the scheduler's statistics.

Headless engines render into an internal `OffscreenTarget` instead of a surface. `Engine::render_to(&target)` and `render_to_image` render immediately, ignoring the scheduler, at the engine's scene time (`Engine::time`, set with `set_time` or by the last rendered `render_frame`). `render_to_image` keeps its target and reuses it for later calls of the same size. Without a surface nothing presents frames, so every headless submission is followed by one non-blocking device poll; `Engine::maintain` does the same on request.

## engine-ios: the Apple host

`engine-ios` exists because of two facts about Apple platforms. iOS may terminate a process, or error its GPU work, if it submits GPU commands after entering the background. And freeing a surface or its layer while the GPU still uses them is a use-after-free. The crate contains the logic that prevents both, and the parts that touch wgpu, Metal and the layer build on it. The platform-independent logic (gate, barrier, records, ledger, acquire policy) uses injected time and is tested on every platform; the host itself builds on Apple platforms (iOS, and macOS for testing).

### Threading model

- **UI thread** (on iOS, the main thread). Receives lifecycle events and display-link ticks. It never waits for the GPU, a drawable or the render thread, and holds no lock the render thread takes: it changes atomics and wakes the render thread.
- **Render thread** (one per process, named `w3d-render`). Owns every wgpu object and makes every wgpu call, including every call into a `Painter`, except the pipeline creation below.
- **Compile threads** (named `w3d-pipelines`). On a frame that needs new pipelines, the renderer creates them on helper threads: the material pipelines on up to 4 threads, the render thread included, and, at the same time, the pipelines of built-in passes the frame runs for the first time (tone mapping, bloom, ambient occlusion, occlusion culling) on up to 3 helpers of their own (the render thread joins them once the draws are built), so up to 7 threads compile at once on a frame that creates both (fewer on devices with fewer than 4 cores; `Renderer::set_compile_threads(1)` keeps everything on the render thread). They create pipelines (and, for passes, their shader modules and layouts) inside error scopes of their own and record and submit nothing; the render thread waits for them, so every job has ended before the encode returns, and they let go of the device before it goes on. The helpers are two small pools the renderer keeps (one for material pipelines, one for passes; at most `threads - 1` each, 3 with the automatic setting), started the first time a frame needs them, parked between frames holding nothing of the device, reused by every later frame and stopped when the renderer is dropped. Reuse matters: wgpu keeps error-scope state for every thread that ever pushed a scope, for the device's life, so a new thread per batch would grow it without bound. Frames whose pipelines exist wake none. The host gives them the render thread's user-interactive QoS (`Renderer::set_compile_thread_setup`), which spawned threads do not inherit.
- **Handler threads**, chosen by the GPU driver, run the scheduled and completed handlers of Metal command buffers. They write atomics of their own buffer's record and nothing else.

The only shared state besides atomics is a diagnostics snapshot behind a mutex that the render thread only `try_lock`s.

### The admission gate and the completion proof

- **One word admits all GPU work.** Every commit-capable call runs inside a `Section` obtained from `Gate::admit` as the render thread's last step before the call. The UI thread's `close` is the first effect of every event that must stop GPU submission: a single atomic operation that cannot panic. Each opening raises an epoch, so work begun before a close can never be admitted after a later reopening.
- **Only one place holds the queue.** The `queue` module is the only code that holds a wgpu queue, and every call there that may commit work takes the admitting `Section` as a witness. Without a section there is no way to reach the queue. Recursive source-scan tests across `engine-ios/src/` and the render-thread modules of `engine-render` enforce this isolation.
- **Observed command queue.** The host puts an observing object in place of the Metal command queue that wgpu-hal uses. It sees every command buffer wgpu creates and when each is scheduled and completed.
- **Release only on proof.** A detached generation's surface is dropped, and its layer released, only once every command buffer it committed has completed (or ended with an error, which is terminal). If any buffer may exist without a record, the surface and layer are kept for the rest of the process; a record found missing halts the host (`Halt::Retained`) at once, also before any detach, so no new epoch opens and no frame is admitted. A timeout is never permission to free.
- **Bounded work.** A fixed number of frames may be in flight; when the records are nearly full, admission is refused and frames are dropped.
- **Failures stop.** A lost device is rebuilt once per process; a second loss halts the host. A lost surface is recreated at most twice per activation, with backoff.

The guarantees and what an application must do in return are in [resource-lifecycle.md](resource-lifecycle.md#apple-surface-lifecycle).

### Painters and the scene painter

What the host draws comes from a `Painter` registered from any thread. It records each frame's command buffers (usually one; one more per side of each frame stage) with `PaintFrame::record`, into encoders the host opens and finishes; the render thread submits them with one submit inside an admitted section, or drops them all. The painter's writes go through an `UploadSink` that exists only inside that section (`write_buffer` and `write_texture` of `ext` resources, and `flush` for a whole `UploadQueue`). The sink gives out no queue (its earlier `queue()` accessor is removed), and neither a sink nor a `Section` can be built outside `engine-ios`. `ScenePainter` is the standard painter: it owns a `Scene` and a `Renderer` and draws them.

Scenes are edited from the UI thread through a `SceneClient`. The client allocates the id of every resource itself (so a creation returns at once), validates meshes, images, materials and WGSL on the calling thread (so those errors are synchronous), and sends one command per change over a channel. The render thread applies the commands in order, a bounded number per call, on every pass and for every registered painter, attached or not (`Painter::service`), so commands for a hidden view do not pile up. The client counts the bytes waiting: a change that carries data (a mesh, vertices, a texture, a storage buffer or a write to one, a shader, instances, immediate data) is refused with `ClientError::Busy` when it would take them past the client's limit (`DEFAULT_QUEUE_LIMIT`, 512 MiB, or `SceneClient::set_queue_limit`); nothing is sent, and the call can be made again later. Removals, small changes (transforms, materials, lights), frame requests and frame hooks are never refused. Errors that can only be found on the render thread are queued for the UI thread. A command that leaves the scene, its settings and its hooks as they were draws no frame in on-demand mode, and a change made from outside the render thread wakes it (`engine_ios::wake`) without requesting a frame for the whole host, so editing one engine does not make another engine's idle view draw. In continuous mode a change requests no frame of its own either: the next display-link tick's frame draws every change made since the previous one. If no tick of the attached view comes within 50 ms of the last one (one and a half tick periods for steady ticks slower than 30 Hz), the render thread draws a change of the attached engine as on demand; `engine_ios::request_frame` and memory warnings still draw at once.

### Extension tiers

The host's guarantees (one word admits all GPU work, nothing committed after a close, release only on proof) hold for the work the host submits. What extension code can do depends on whether it is handed wgpu objects, because in wgpu 31 every wgpu object leads back to its device and that device's queue in safe Rust: `as_core()` on a buffer, texture, view, sampler, bind group, layout, pipeline, shader module or encoder gives the `wgpu_core` object, its `ParentDevice::device()` the device, the device's `get_queue()` the queue, and `wgpu::Queue::from_core` a `wgpu::Queue`. Withholding the `wgpu::Device` alone therefore does not keep code away from the queue. There are three tiers:

| Tier | Who | Gets | Guarantee |
|---|---|---|---|
| Owner | the code that made the device: `Engine`, `GpuContext`, the caller of `Renderer`, `OffscreenTarget`, `RenderSurface`; the Apple host itself | the device and the queue | it is the gate; handing an owner object to a plugin grants it trust |
| Restricted (the default) | safe `FrameHooks` and `Painter` code; applications that only edit scenes through `SceneClient`, the C ABI or the Swift scene API | `engine_render::ext`: `Gpu` (create resources), `Recorder` (record into encoders the engine owns), `Staging` and the `UploadSink` (stage writes), opaque handles, plain data | cannot reach the engine's wgpu device or queue, or any object that leads to them, so it cannot submit, present, write the queue, poll or wait on them outside the host's frame |
| Trusted | `unsafe { ctx.trusted() }` in a hook, `unsafe { frame.trusted() }` in a painter, `unsafe { handle.as_raw() }`; `unsafe impl NativeMetal`; C `w3d_engine_set_native_hooks` and Swift `setNativeHooks` | raw wgpu, or the Metal device and encoders | none from the host: the code keeps the contract of `FrameContext::trusted` (create and drop resources, encode and stage only, also with what it reaches from the objects; never submit, present, write the queue, poll, wait or map; keep no queue; keep the device or resources past a call only to use them under the same contract in later calls, never after device loss) |

Wrapping a wgpu object into an `ext` handle (`Gpu::new`, `Recorder::new`, the references' `new`, `Gpu::adopt_*`, `UploadQueue::staging`) is safe, since only code that holds the object can do it; unwrapping one is `unsafe`. A crate with `#![forbid(unsafe_code)]` is therefore restricted by construction, and `unsafe` is what an audit greps for. `ext` handles carry the generation of the device they were made on, so a handle kept across device loss is refused (`RenderError::Extension`, nothing recorded) instead of reaching wgpu as a device mismatch, which would halt the Apple host.

Restricted is not a sandbox. What is proven is that safe code cannot reach the engine's wgpu device and queue, so it cannot submit, present, write, poll or wait on them outside the host's frame. Restricted code can still create invalid resources (a device error, on which the Apple host fails), panic, or spend a lot of CPU and GPU time. Nor does the boundary stop it from making GPU objects of its own: safe Rust with another dependency can create its own Metal command queue (`objc2-metal`) or its own wgpu instance and device (wgpu is re-exported), and wrap that device's objects with the safe `Gpu::adopt_*` and the references' `new` under the engine's generation, where they reach wgpu as a device mismatch (a device error). The host does not police work on queues it does not own; its guarantees are about its own queue. The restricted API also lacks some of wgpu for now (render bundles, indirect draws, query sets, buffer mapping and readback, texture copies, mesh and ray-tracing pipelines, immediates): code that needs them takes the trusted tier.

Trusted code is outside every guarantee of the host: work it submits by itself escapes the gate, can happen during or after a close, and is not reliably told apart by the observer's counters. In this repository only `ScenePainter` (which calls `Renderer::encode_frame` with the device), `NativeMetalHooks` (which hands native code its Metal encoders) and tests marked as such call `trusted()` (an `engine-ios` scan test holds the host to the first two); the examples and the built-in `ClearPainter` and `TrianglePainter` are restricted and contain no `unsafe`. C and Swift have no restricted hook of their own (C has no notion of safe code): a C or Swift application is restricted as long as it installs no native hooks. MSL fragment stages are trusted *input*: they receive no queue, but their source reaches Metal unchecked under its own safety contract.

The proof is structural: the restricted surface hands out no wgpu object (a source scan), external code cannot reach one through it (compile-fail doctests, each paired with the one-line change that compiles, which run on every platform), and `tests/gpu_extension_boundary.rs` shows that the restricted API is enough to draw, compute and stage and that stale handles are refused.

### wgpu upgrade checklist

The restricted tier does not depend on what wgpu objects can reach, because it hands none out; the *trusted* contract and the threat model do. `engine-render` therefore fails a test (`the_resolved_wgpu_is_the_audited_one`) unless `Cargo.lock` resolves `wgpu` and `wgpu-core` 31.0.1, and `engine-ios` pins `wgpu = "=31.0.1"` for its command-queue observer (`the_resolved_wgpu_is_the_pinned_one`). Before moving the pin:

1. **Re-run the route.** `raw_wgpu_objects_recover_the_queue` in `crates/engine-render/tests/gpu_extension_boundary.rs` recovers the queue from a raw view and encoder in safe Rust. If it stops compiling or passing, find out which route closed and whether another opened (new `as_core`-like accessors, new public re-exports of `wgpu_core` or `wgpu_hal`, `as_hal` turning safe), and update the threat model above and in `ext`'s module documentation.
2. **Re-check the restricted surface.** Add any new wgpu object type to `WGPU_OBJECTS` in `engine-render`'s scan module and `engine-ios`'s `scan_tests.rs`; check that the plain-data wgpu types `ext` passes through (descriptors, `Operations`, `ColorTargetState`, `VertexBufferLayout`, `Features`, `Limits`) still hold no object.
3. **Re-check the trusted contract.** The `# Safety` sections of `FrameContext::trusted`, `PaintFrame::trusted` and the handles' `as_raw` list what trusted code must not do (submit, present, write the queue, poll, wait, map); add whatever the new wgpu lets an object do that the host's gate relies on not happening.
4. **Re-check the Apple host.** Follow the upgrade checklist at the top of `crates/engine-ios/src/observer.rs` (selectors sent to the queue, internal labels, command buffers per frame), and check whether the vendored `wgpu-hal` fix ([vendor/README.md](../vendor/README.md)) is still needed.
5. **Move the pins together**: the workspace `wgpu` dependency, `engine-ios`'s exact pin, both lockfile tests, and the versions named in this section and in `CHANGELOG.md`.

## C ABI conventions

`engine-ffi` exposes the host and scene client as a C ABI declared in [`include/w3d_engine.h`](../include/w3d_engine.h) (ABI revision 1). Its conventions, in summary; the header is authoritative:

- **Threads.** Unless stated otherwise, functions must be called on the UI thread; another thread gets `W3D_STATUS_WRONG_THREAD` and nothing changes. No function waits for GPU work, a drawable or a frame; `w3d_engine_poll_error` may wait briefly for a lock the render thread holds while it hands over messages.
- **Handles.** Opaque 64-bit values; 0 is never valid. A destroyed or unknown handle is rejected with `W3D_STATUS_INVALID_HANDLE`, never undefined behaviour.
- **Ownership.** The library copies accepted payloads before the call returns.
- **Errors.** Every function returns a `W3DStatus`. `w3d_last_error_message` describes the last failure on the calling thread. A Rust panic never crosses the boundary; it is reported as `W3D_STATUS_PANIC`.
- **Asynchrony.** The render thread applies scene changes in order. An optional per-frame target lets a large load span several frames. Poll `w3d_engine_poll_error` for problems found on the render thread. Payload calls can return `W3D_STATUS_REFUSED` when the engine's waiting changes would exceed the 512 MiB queue budget. They check admission before reading the payload or allocating its copy. See [Upload budget](resource-lifecycle.md#upload-budget).
- **Capabilities.** `w3d_library_capabilities()` reports what the build compiled in (`W3DCapability`: native Metal, MSL fragment stages, order-independent transparency); the experimental entry points answer as the header's table says when a bit is missing.
- **Mathematics.** Column-major `float[16]` matrices, right-handed, +Y up, camera looking down -Z, radians, linear RGBA colours (unless a parameter says sRGB), screen positions in pixels with a top-left origin.
- **Versioning.** `w3d_abi_version()` returns the revision of the linked library; compare it with `W3D_ABI_VERSION` before calling anything else.

Using the ABI directly, and the Swift package built on it, are described in [swift-integration.md](swift-integration.md).

## Extension points

| Mechanism | Use |
|---|---|
| Custom WGSL material (`Scene::add_shader`, `Material::custom`) | Your own vertex and fragment shaders on top of the frame-globals prelude. |
| `VertexSemantic::Custom` attributes | Per-vertex data the engine does not interpret (locations 5..=10). |
| Application storage buffers (`Scene::add_buffer`, `Material::with_buffer`) | Read-only data tables in `@group(2)`, rewritten from the CPU or written by compute. |
| `RawBindGroup` | A complete application-built `@group(2)` (owner code: `RawBindGroup::new` takes raw wgpu objects). |
| `FrameHooks` | Code that runs inside the frame's encoder before and after the main pass, and frame stages recorded into encoders of their own. Restricted by default (`engine_render::ext`); raw wgpu through `unsafe` `FrameContext::trusted` ([extension tiers](#extension-tiers)). Installed hooks are reachable by type (`Engine::hooks`, `hooks_mut`, `take_hooks`). |
| `NativeMetal` (Apple host; experimental, feature `experimental-metal`) | Metal encoded into frame stages with encoders the engine creates, ends and submits; never a command buffer, queue or drawable. Trusted (an `unsafe trait`). |
| `FullscreenPass` | Post-processing: a fullscreen triangle with your fragment shader. The pass owns the sRGB output encoding and caches pipelines per output format. Restricted: takes `ext` handles. |
| `ComputeTask` | Compute dispatches from hooks. Restricted: takes `ext` handles. |
| `ModelLoader` trait | Loaders for other model formats; the output is plain `ModelData`. |
| `Painter` trait (Apple host) | A different renderer behind the host's lifecycle machinery. Restricted by default (`PaintFrame::record`); raw wgpu through `unsafe` `PaintFrame::trusted`. |

Details and examples: [custom-rendering.md](custom-rendering.md).

## Design rules

- **Rendering only.** No component system, scripting, physics or animation. Applications attach their own meaning to geometry.
- **Errors are values.** Library code does not use `unwrap`, `expect` or `panic!` (checked by a test in `engine-render`). GPU validation errors are captured and reported through `RenderError` or `Engine::take_errors`, replacing wgpu's panicking default handler.
- **No hidden queue access** in the renderer (see above).
- **Unsafe is confined.** `engine-core` forbids it and `engine-render` denies it. Its `unsafe` functions are explicit opt-ins: the constructor `GpuContext::with_unsafe_surface_target`, the trusted extension tier (`FrameContext::trusted`, the `ext` handles' `as_raw`) and the experimental MSL fragment stages. The Apple host and the C ABI use it where the platform requires.
