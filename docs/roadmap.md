# Roadmap and known limitations

The engine is at version 0.1.1 and pre-1.0: APIs may change between minor versions. This page lists what is known to be missing or rough. It is a list of limitations, not a schedule; nothing here is promised.

## Scope

The engine renders. It has no entity-component system, scripting, physics or animation, and will not grow them. Applications attach their own meaning to geometry and drive the scene from their own code. Features that fit the rendering-only scope can be added; see [CONTRIBUTING.md](../CONTRIBUTING.md).

Not implemented today:

- skinning and morph targets, and post-processing effects other than tone mapping and bloom. Built-in lighting is one directional light with optional cascaded shadow maps, up to 16 point and spot lights per frame in a forward loop, or 256 with tiled lighting, culled per fragment by a world-space grid built on the CPU (64 × 64 columns and 64 slabs over the lights' spheres; not clustered in view depth; shadows for up to 16 layers of the 16 nearest), blended surfaces sorted back to front or, on Apple GPUs, weighted blended order-independent transparency (an approximation where layers overlap; no per-pixel lists of exact layers), one ambient light with optional screen-space ambient occlusion, and optional image-based lighting from one environment (spherical-harmonic diffuse light, prefiltered specular reflections, no local reflection probes), shaded by the Lambert or the metallic-roughness PBR shader. These are not planned as built-in features; custom shaders ([custom-rendering.md](custom-rendering.md)) can implement them in application code. Whether any of them belongs in the engine in the future is open.
- culling of nodes drawn with custom shaders and of dynamic meshes. The renderer culls nodes with a built-in shader and a static mesh against the camera's frustum on the CPU and, with `RenderSettings::occlusion_culling`, their instances against the view and the depth prepass on the GPU; for the rest use `Node::visible`, `engine_core::Frustum` and the bounds helpers in your own code.
- bindless materials and multi-draw indirect: materials are bound per batch and every culled batch is its own indirect draw.
- hierarchy of nodes. Nodes are flat.
- glTF animation, skins and external buffers. The loader reads static geometry and embedded (data URI) buffers only; external references are rejected with `AssetError::ExternalReference`.

## Platform status

- **macOS (Apple silicon):** verified by the automated tests, including the GPU tests, and by running every example. Intel Macs have not been tried.
- **iOS simulator and device:** the demo app and the Swift package were run on an iPhone 18 Pro simulator (iOS 27.0 on `wgpu` 30.0.2; iOS 27.2 on `wgpu` 31.0.1) and on a physical iPhone 18 Pro (iOS 27.2.1), including background/foreground cycles, lock/unlock and rotation. See [verification.md](verification.md) for exactly what ran. On `wgpu` 31.0.1 the simulator runs only with the vendored `wgpu-hal` fix described below. Also not run: iOS versions below 27 (the binaries target iOS 15.0), iPad, the x86_64 simulator slice at run time, a system-generated memory warning (only the API path) and a real device loss (only simulated, on macOS, never observed on hardware).
- **Linux, Windows, Android, Web:** other platforms are not runtime-tested. Linux compiles (`cargo check` of the library crates); nothing has been run there, and the build uses wgpu, which supports those backends, but this project has not exercised them. `engine-core` also checks for `wasm32-unknown-unknown`.
- **Not on crates.io.** Use a git dependency ([getting-started.md](getting-started.md#using-the-crates-as-dependencies)).

## Apple host

- **One attached surface per process.** The host has a single render thread and one attached generation. Two views cannot be shown at the same time.
- **wgpu is pinned to an exact version (`=31.0.1`) in the Apple host.** The host depends on wgpu-hal internals: it substitutes an observing object for the Metal command queue that wgpu-hal uses, in order to prove GPU completion. Upgrading wgpu means redoing that integration. A checklist is at the top of `crates/engine-ios/src/observer.rs`, and a test fails unless the resolved wgpu version is the pinned one, so an accidental upgrade cannot pass CI unnoticed.
- **`wgpu-hal` is vendored, temporarily.** `wgpu-hal` 31.0.1 aborts the process in the iOS simulator when the Metal device is created. The workspace builds it from `vendor/wgpu-hal` with the upstream fix ([gfx-rs/wgpu#11209](https://github.com/gfx-rs/wgpu/pull/11209)) applied through `[patch.crates-io]`. A Rust project that depends on these crates by git does not inherit that patch (Cargo applies `[patch]` only in the root workspace), so it must add the same `[patch.crates-io]` entry to run in the simulator. The copy goes away when a crates.io release contains the fix; see [vendor/README.md](../vendor/README.md).
- `panic = "unwind"` is required in the application's profile; the crate refuses `abort`.

## Swift package and C ABI

- **Prebuilt XCFramework releases are tag-only.** Starting at `v0.1.0`, version tags ship a checksummed prebuilt `WGPU3DEngineFFI` XCFramework attached to the GitHub release for URL-based SwiftPM dependencies; `main` keeps the local build path (`tools/build/build-xcframework.sh`) for contributors.
- **iOS 15 to 26 untested.** The deployment target is 15.0 (verified by building); the lowest OS version run is iOS 27.
- **x86_64 simulator slice built, not run.** iPad not run.
- **Device loss on hardware never observed.** Recovery has been exercised by simulation only.
- **No AppKit view.** On macOS the package builds and its tests run, but `EngineView` and `EngineUIView` are UIKit-only; a macOS app must drive `Engine.tick(layer:view:)` itself.
- **One live surface per process.** A second engine view waits until the first has left its window and retired its surface.
- **8 command buffers per presented frame** are committed by the Apple host. All of them come from wgpu's submit and present paths ([performance.md](performance.md)); reducing the count needs a change in wgpu (see [below](#performance-gated-or-not-scheduled)).

## Extensions

- **The restricted extension API is a subset of wgpu.** It has no render bundles, indirect draws, query sets or timestamps, buffer mapping or readback, texture copies, mesh or ray-tracing pipelines, or immediates; hooks and painters that need them use the trusted tier (`unsafe`), which the Apple host's guarantees do not cover ([extension tiers](architecture.md#extension-tiers)).
- **Invalid descriptors are device errors.** `ext::Gpu::create_buffer`, `create_texture`, `create_sampler` and `create_bind_group_layout` do not capture validation errors, so an invalid descriptor from restricted code is an uncaptured device error, which halts the Apple host. Bind groups, pipelines and shaders are checked and returned as errors.
- **No run-time switch for the trusted tier.** Trust is opted into with `unsafe` at compile time; a host cannot refuse trusted hooks or painters at run time.
- **No restricted hook in C or Swift.** C has no notion of safe code; a C or Swift application is restricted only as long as it installs no native Metal hooks.
- **The boundary is audited for one wgpu.** Moving the `wgpu` pin means following the [wgpu upgrade checklist](architecture.md#wgpu-upgrade-checklist). The lockfile test checks this workspace's `Cargo.lock` only: `engine-render` asks for `wgpu = "31.0.1"` (a caret requirement), so an application that resolves a later 31.x patch is not covered by it.
- **Not every command wgpu would reject is refused.** Draw ranges are not checked against the bound buffers, a vertex slot not against `max_vertex_buffers`, and copies involving index buffers not against the WebGL-only downlevel rule; such commands from restricted code still reach wgpu (a validation error when the frame is finished).
- **A device generation is not bound to a device after `Renderer::invalidate_device`.** Until the next encode, owners may stamp resources for the coming device with `Renderer::gpu`; if the owner then encodes with another device than the one it stamped for, those handles pass the generation check. This is owner misuse the check cannot catch.
- **The source scans are guard rails, not a parser.** The tests that check the restricted surface for wgpu objects read `pub fn` signatures and `pub` fields of a list of files; `pub const fn`, trait methods, associated types and macro-generated items, and files outside the list, were checked by review instead.

## Rough edges

These are behaviours that work as designed but are likely to surprise:

- **`camera_mut`, `node_mut` and `material_mut` always bump the scene revision,** whether or not you change anything, so calling them every frame defeats on-demand rendering. The setters (`set_camera`, `set_node_transform`, `set_material_color`, ...) compare the new value with the current one and leave the revision alone when they are equal; use them in code that runs every tick.
- **`FullscreenPass` cannot derive bind group layouts for storage textures or external textures.** With `bind_group_layouts: None`, a fragment shader that uses either is rejected; pass explicit layouts for it.
- **A hook that renders without an intermediate texture gets a new scene-colour generation every frame.** When `FrameHooks::intermediate_format` returns `None`, the main pass renders into the caller's target, whose view the renderer cannot track (a surface hands out a new texture every frame). `FrameContext::scene_color_generation` then changes on every frame, so a bind group cached under it is re-created each frame. Use an intermediate format if the hook needs a stable key.
- **The Apple host's scene client uses the always-marking accessors for some edits.** Material colour and parameter changes and node tint, visibility, material and instance changes are applied with `material_mut` and `node_mut`; only node transforms and the camera use the comparing setters. Frames in the host are driven by requests rather than by the scene revision, so this does not cause extra frames there. It matters only if you rely on `Scene::revision` after a host edit.

## Performance: gated or not scheduled

These came out of the December 2026 performance work. None is scheduled; each says what would bring it back.

- **Persistent instance blocks (gated on a use case).** Instanced nodes still write every instance record each frame (800 KB for 10 000 instances; on an iPhone 18 Pro the flush of those bytes was about 0.35 ms of an 8.33 ms frame). Keeping a node's instance block on the GPU between frames would remove that, at the cost of a stateful cache that has to survive rollback, occlusion-culling layouts and device loss. It is worth doing only for applications that really draw hundreds to thousands of instances per node; until one does, it is not planned. The cheap parts (each shadow caster written once, compact sort keys) are done.
- **Fewer empty Metal command buffers (not done here; upstream).** wgpu 31 creates a Metal command buffer for every pass and for several bookkeeping steps, so a frame commits 8 (2 more per extra pass), 5 of them empty, plus a second, empty submit at present. They cost about 0.1 ms of CPU per frame on an M5 Pro. Creating them lazily belongs in `wgpu-hal`; a change to the vendored copy for performance is not accepted, so this waits for wgpu (an issue is being prepared).
- **Precompiled Metal libraries (revisit after device data).** The first launch after install compiles every shader (on an iPhone 18 Pro, 1.1 s from process start to the first frame, about 500 ms of it shader compilation, before the parallel compile). Shipping metallibs would remove that but needs one set per OS generation, a larger package, another change to the vendored `wgpu-hal` and does nothing for custom shaders. Decided after the parallel compile has been measured on a device and it is known how often users launch cold.
- **Lazy `IcbContext` (upstream).** Opening the Metal device runs wgpu-hal's indirect-command-buffer probe and compiles its kernels: about 140 ms of a cold first launch on the iPhone (152 ms cold, 13 ms warm), about 45 ms on the Mac. The engine issues no multi-draws, so it never uses what the probe enables. Building it lazily or asynchronously is a `wgpu-hal` change, to be proposed upstream.
- **Tell the scheduler the frame deadline (not scheduled).** On an iPhone 18 Pro the render thread runs mostly on efficiency or mostly on performance cores, chosen per launch, and its CPU time per frame differs by about 60% between the two (about 2.1 against 1.3 ms for the 10 000-node grid); the after build of the December work ran in the slow placement more often in untraced launches although it is as fast or faster at equal placement ([verification.md](verification.md#device-b1-at-10-000-nodes-core-placement)). Joining the render thread to an `os_workgroup` (for example the display link's work interval) would tell the system the frame's deadline, so placement and clock follow the deadline rather than the thread's recent load. Brought back by a measurement showing missed frames or a pacing difference on a device; to be judged by frame pacing and wall time, not by raw CPU µs.
- **A sort with less memory traffic (deferred).** A variant of the compact sort that swaps the sorted list in instead of copying it back (or permutes in place) moves 37% fewer bytes and is the fastest sort on every Mac core class, but it was not measured on a device and, on the Mac, runs in the same lower-clock class as the shipped sort, so it is not expected to change the core placement above. Kept as a local patch outside the repository; brought back if a device measurement at equal placement shows the sort's memory traffic matters.
- **A shorter settle interval (needs a lock test).** The Apple host waits 50 ms of continuous activity before it draws after activation (`settle_ns`, `HostConfiguration.settleInterval`). On an iPhone 18 Pro that is about 88% of the time from a resume to the first frame (about 57 ms; 7 ms with 1 ms). It guards against the short spurious activation that locking the phone can produce; it stays 50 ms until a test with real lock activations shows that a shorter value still holds. Apps can already shorten it.
- **Per-draw light lists built on the CPU (superseded).** Proposed to cut the cost of the plain loop at 16 lights (S07 16 on an iPhone 18 Pro: 4.25 ms against URP Forward+'s 3.22 ms; 64 lights: 7.48 against 6.20 ms, 3 AB/BA pairs). A per-draw list gains nothing for a large draw such as one ground under every light. The [light culling grid](performance.md#light-culling-grid) culls per world cell instead, for the plain loop and tiled lighting alike, needs neither the depth prepass nor a GPU pass, and replaced the screen-tile culling that tiled lighting used.

## Documentation and measurements

- Benchmark numbers exist for one macOS machine only; on iOS there are observations from the demo app's log, not benchmarks ([performance.md](performance.md)).
- What has been run, and what has not, is in [verification.md](verification.md). The Swift package and C ABI are documented in [swift-integration.md](swift-integration.md).
