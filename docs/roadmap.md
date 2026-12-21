# Roadmap and known limitations

The engine is at version 0.1.1 and pre-1.0: APIs may change between minor versions. This page lists what is known to be missing or rough. It is a list of limitations, not a schedule; nothing here is promised.

## Scope

The engine renders. It has no entity-component system, scripting, physics or animation, and will not grow them. Applications attach their own meaning to geometry and drive the scene from their own code. Features that fit the rendering-only scope can be added; see [CONTRIBUTING.md](../CONTRIBUTING.md).

The [architectural rendering guide](mobile-rendering.md) covers clustered lighting, baked local probes, decals, forward glass, fog, SSAO and LUT grading. These modes have explicit input requirements and fallbacks. The forward wgpu renderer remains the default. Apple-native improvements need supporting measurements.

The current limitations include

- Skinning and morph targets.
- culling of nodes drawn with custom shaders and of dynamic meshes. The renderer culls nodes with a built-in shader and a static mesh against the camera's frustum on the CPU and, with `RenderSettings::occlusion_culling`, their instances against the view and the depth prepass on the GPU; for the rest use `Node::visible`, `engine_core::Frustum` and the bounds helpers in your own code.
- bindless materials and multi-draw indirect: materials are bound per batch and every culled batch is its own indirect draw.
- hierarchy of nodes. Nodes are flat.
- glTF animation and skins. The ordinary runtime loader accepts static geometry and embedded buffers and rejects external references with `AssetError::ExternalReference`. The [offline compiler](texture-streaming.md) can resolve local buffers and images under the source directory.
- A process-wide memory ceiling for model loading. [Optional glTF resource limits](rust-api.md#optional-gltf-resource-limits) cover input, buffers and image payloads. Decoder scratch, metadata and allocator overhead still need separate measurement.

## Platform status

- **macOS (Apple silicon):** verified by the automated tests, including the GPU tests, and by running every example. Intel Macs have not been tried.
- **iOS simulator and device:** the demo app and the Swift package were run on an iPhone 18 Pro simulator (iOS 27.0 on `wgpu` 30.0.2; iOS 27.2 on `wgpu` 31.0.1) and on a physical iPhone 18 Pro (iOS 27.2.1), including background/foreground cycles, lock/unlock and rotation. See [verification.md](verification.md) for exactly what ran. On `wgpu` 31.0.1 the simulator runs only with the vendored `wgpu-hal` fix described below. The Swift package tests also passed on an iPhone 17 Pro simulator with iOS 26.5. Also not run: iOS versions below 26.5 (the binaries target iOS 15.0), and on a device any version below 27, iPad, the x86_64 simulator slice at run time, a system-generated memory warning (only the API path) and a real device loss (only simulated, on macOS, never observed on hardware).
- **Linux, Windows, Android, Web:** rendering is not tested on these platforms. CI builds the workspace and runs the test suite on Ubuntu, where GPU tests skip themselves without an adapter; rendering there has not been checked. The build uses wgpu, which supports those backends, but this project has not exercised them. `engine-core` also checks for `wasm32-unknown-unknown`.
- **Not on crates.io.** Use a git dependency ([getting-started.md](getting-started.md#using-the-crates-as-dependencies)).

## Apple host

- **One attached surface per process.** The host has a single render thread and one attached generation. Two views cannot be shown at the same time.
- **wgpu is pinned to an exact version (`=31.0.1`) in the Apple host.** The host depends on wgpu-hal internals: it substitutes an observing object for the Metal command queue that wgpu-hal uses, in order to prove GPU completion. Upgrading wgpu means redoing that integration. A checklist is at the top of `crates/engine-ios/src/observer.rs`, and a test fails unless the resolved wgpu version is the pinned one, so an accidental upgrade cannot pass CI unnoticed.
- **`wgpu-hal` is vendored, temporarily.** `wgpu-hal` 31.0.1 aborts the process in the iOS simulator when the Metal device is created. The workspace builds it from `vendor/wgpu-hal` with the upstream fix ([gfx-rs/wgpu#11209](https://github.com/gfx-rs/wgpu/pull/11209)) applied through `[patch.crates-io]`. A Rust project that depends on these crates by git does not inherit that patch (Cargo applies `[patch]` only in the root workspace), so it must add the same `[patch.crates-io]` entry to run in the simulator. The copy goes away when a crates.io release contains the fix; see [vendor/README.md](../vendor/README.md).
- `panic = "unwind"` is required in the application's profile; the crate refuses `abort`.
- **The upload budget is opt-in.** Backgrounding the app during a large upload still needs a manual device test. See [Upload budget](resource-lifecycle.md#upload-budget).

## Swift package and C ABI

- **Prebuilt XCFramework releases are tag-only.** Starting at `v0.1.0`, version tags ship a checksummed prebuilt `WGPU3DEngineFFI` XCFramework attached to the GitHub release for URL-based SwiftPM dependencies; `main` keeps the local build path (`tools/build/build-xcframework.sh`) for contributors.
- **iOS 15 to 26.4 untested.** The deployment target is 15.0 (verified by building). The lowest OS version run is iOS 26.5, with the Swift package tests on a simulator only; the demo app and device runs used iOS 27.
- **x86_64 simulator slice built, not run.** iPad not run.
- **Device loss on hardware never observed.** Recovery has been exercised by simulation only.
- **No AppKit view.** On macOS the package builds and its tests run, but `EngineView` and `EngineUIView` are UIKit-only; a macOS app must drive `Engine.tick(layer:view:)` itself.
- **One live surface per process.** A second engine view waits until the first has left its window and retired its surface.
- **No visibility policy.** A hidden `EngineUIView` that stays in its window keeps the surface. A visibility policy (release when hidden, reclaim when shown) is not implemented; remove the view from its window or call `tearDown()` ([switching between engine views](swift-integration.md#switching-between-engine-views)).
- **No per-upload size cap.** There is no per-upload size cap separate from the queue budget, and no C function that asks whether an upload would be admitted. `makeTexture(cgImage:)` checks the image size first but converts the image before the queue budget is checked.
- **`makeTexture(cgImage:)` always redraws the image.** Copying the provider bytes took longer in measurements. The image's public metadata cannot reliably distinguish masked or colour-keyed images, which draw differently from their provider bytes.
- **Build fingerprint for local verification.** The static library carries a source fingerprint for the build tools. The C ABI provides no accessor for it. See [XCFramework freshness checks](verification.md#xcframework-freshness-checks).
- **Miri does not run in CI.** It needs a sysroot prepared online, so the descriptor reads of `engine-ffi` are not checked for uninitialized input.
- **8 command buffers per presented frame** are committed by the Apple host. All of them come from wgpu's submit and present paths. Reducing the count needs a change in wgpu. See [gated performance work](#gated-performance-work).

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
- **A blended instanced node is sorted as one draw, by its origin.** Its instances are drawn in array order ([order-independent transparency](rust-api.md#order-independent-transparency-experimental-apple-gpus)).
- **One staging buffer per readback.** Each readback request allocates its own buffer. There is no staging ring. See [Offscreen rendering](rust-api.md#offscreen-rendering).

## Gated performance work

The renderer supports bounded in-process material pipeline warmup. The Apple host accepts timed display-link requests with opt-in fixed or adaptive cadence. These controls still need representative, matched device evidence for startup, whole-frame performance or energy claims.

A separate Metal 4 path and the R11–R18 work remain deferred. The project has no built-in mobile deferred renderer. The separately cooked UE Mobile Deferred reference is a benchmark configuration. Any native renderer change requires matched evidence of a whole-frame gain without a memory or energy regression.

The items below remain open.

- **Reusing records across multiple draws.** The [single-node path](performance.md#reusing-instance-records) covers one unchanged instanced draw with shadows and occlusion culling disabled. Extending this to multiple draws would require tracking order and ranges across all passes, rollback, buffer growth and device loss. Revisit when a measured workload justifies the additional state.
- **Fewer empty Metal command buffers (not done here; upstream).** wgpu 31 creates a Metal command buffer for every pass and for several bookkeeping steps, so a frame commits 8 (2 more per extra pass), 5 of them empty, plus a second, empty submit at present. They cost about 0.1 ms of CPU per frame on an M5 Pro. Creating them lazily belongs in `wgpu-hal`; a change to the vendored copy for performance is not accepted, so this waits for wgpu (an issue is being prepared).
- **Precompiled Metal libraries (revisit after cold-device measurements).** An earlier iPhone 18 Pro run before parallel compilation took 1.1 s from process start to first present after install, with about 500 ms of shader compilation. In the later startup investigation, roughly 94% of the Mac probe's cold first frame was spent in Metal runtime MSL compilation, and the simulator saw roughly 0.5 to 1.2 s of extra compile work in its cold cases. The later historical iPhone records left a gap of about 505 ms between scene load and first present. The Phase 3 iPhone prewarm comparison captured the three startup marks, with one first-after-install launch and unobserved cache state. Repeated cold-device runs with phase timings are still needed to estimate the first-frame compilation cost. Shipping metallibs needs one set per OS generation, a larger package and another change to the vendored `wgpu-hal`. Custom shaders would still compile at runtime. See [the historical investigation](performance.md#historical-startup-investigation) and [the Phase 3 iPhone comparison](performance.md#phase-3-iphone-prewarm-comparison).
- **Indirect draw argument validation (revisit after a cold iPhone run).** `VALIDATION_INDIRECT_CALL` stays enabled. Disabling it in the historical simulator probe reduced cold launch by 62 ms, with most of the compile cost shifting from device open to first-frame pipelines, and removed wgpu's checks on indirect draw arguments. The Phase 3 iPhone runs varied prewarm only. Revisit validation after cold-device measurements can isolate its startup cost. See [the Phase 3 iPhone comparison](performance.md#phase-3-iphone-prewarm-comparison).
- **Create built-in shader modules on first use.** Renderer setup creates all three modules, at a cost of about 4 to 8 ms in the Mac probe. Most scenes use only one.
- **Rendering device creation requires admission.** The host opens the wgpu device in an admitted section once an active app has opened a submission epoch. Compiler prewarm compiles a small separate Metal library during app startup. See [Apple host startup](performance.md#apple-host-startup).
- **Lazy `IcbContext` (upstream).** Opening the Metal device runs wgpu-hal's indirect-command-buffer probe and compiles its kernels: about 140 ms of a cold first launch on the iPhone (152 ms cold, 13 ms warm), about 45 ms on the Mac. The engine issues no multi-draws, so it never uses what the probe enables. Building it lazily or asynchronously is a `wgpu-hal` change, to be proposed upstream.
- **Evaluate render-thread workgroup scheduling.** On an iPhone 18 Pro the render thread runs mostly on efficiency or mostly on performance cores, chosen per launch, and its CPU time per frame differs by about 60% between the two (about 2.1 against 1.3 ms for the 10 000-node grid). The after build of the December work ran in the slow placement more often in untraced launches although it is as fast or faster at equal placement ([verification.md](verification.md#device-b1-at-10-000-nodes-core-placement)). The timed host can reject late work and bound lead. Joining an `os_workgroup` would add a system scheduler hint. Revisit it if device traces show missed frames or a pacing difference. Compare frame pacing and wall time.
- **A sort with less memory traffic (deferred).** A variant of the compact sort that swaps the sorted list in instead of copying it back (or permutes in place) moves 37% fewer bytes and is the fastest sort on every Mac core class, but it was not measured on a device and, on the Mac, runs in the same lower-clock class as the shipped sort, so it is not expected to change the core placement above. Kept as a local patch outside the repository; brought back if a device measurement at equal placement shows the sort's memory traffic matters.
- **A shorter resume settle interval (needs a lock test).** The first activation of a process skips the settle interval. After the app first leaves the active phase, the host requires continuous activity for the configured interval (`settle_ns`, `HostConfiguration.settleInterval`), which defaults to 50 ms. Historical iPhone 18 Pro resumes took about 57 ms to the first frame with the default and 7 ms with a 1 ms interval. Test real lock activations on a physical device before lowering the default. Apps can configure the resume interval.
- **Per-draw light lists built on the CPU (superseded).** A per-draw list cannot narrow the work for a ground mesh under every light. The world-space grid culls per cell in both lighting modes without a depth prepass or a GPU culling pass. On the iPhone 18 Pro, S07-16 passed the image gate. Its GPU busy time per frame was 3.233 ms over three grid runs, down from a historical 4.250 ms. S07-64 remains inconclusive. See [light grid on iPhone 18 Pro](performance.md#light-grid-on-iphone-18-pro).

## Documentation and measurements

- The iOS simulator CI workflow includes the Swift package and demo smoke tests. Maintainers launch physical device runs separately.
- Performance measurements cover Apple silicon Mac, simulator and iPhone runs, each with its recorded workload and provenance. The [iPhone comparison](../benchmarks/unreal-ios/README.md#device-checkpoint-results) has checkpoint and sampled process-footprint evidence for the all-resident IFC workload. The full lit U03 checkpoint gate remains unresolved, and architectural device timing and energy comparisons remain unqualified.
- What has been run, and what has not, is in [verification.md](verification.md). The Swift package and C ABI are documented in [swift-integration.md](swift-integration.md).
