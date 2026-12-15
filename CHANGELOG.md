# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html). Before 1.0, minor versions may contain breaking changes.

## Unreleased

### Added

- HDR rendering and tone mapping: `RenderSettings::tone_mapping` (`ToneMapping::None` by default; `Clamp`, `Reinhard`, `Aces` — Krzysztof Narkowicz's fit of the ACES filmic curve — and `Neutral`, the Khronos PBR Neutral curve) renders the main pass into an engine-owned `Rgba16Float` texture (`HDR_FORMAT`; MSAA resolves into it) and maps it into the output with a built-in fullscreen pass, which also does the sRGB encode the output needs. `Scene::exposure` / `Scene::set_exposure` scale the scene colour before the curve. Hooks see the floating-point scene colour; hooks that request an intermediate format of their own get no tone mapping and can use the curves from `TONE_MAPPING_WGSL`. `Renderer::main_pass_format` gives the main pass's format for `Renderer::resolve_sample_count`.
- Benchmark: the 1 000-node scene is also measured with HDR and ACES tone mapping.
- Frustum culling: nodes drawn with a built-in shader, not instanced and with a `MeshUsage::Static` mesh are skipped when their bounds (the mesh's bounds under the node's transform) are entirely outside the camera's view, counted in the new `RenderStats::nodes_culled`. On by default; `RenderSettings::frustum_culling` and `Node::cull` (`Node::with_cull`) turn it off. Nodes with custom shaders, instanced nodes and nodes with dynamic meshes are always drawn. The test is conservative, and a GPU test checks that culled and unculled frames are pixel-identical. `engine_core::Frustum` (planes from a view-projection matrix; point, box and sphere tests) is new.
- Benchmark: a scene of 8 192 nodes mostly outside the view, measured with culling on and off.
- GPU timing: `GpuConfig::timestamp_queries` requests `wgpu::Features::TIMESTAMP_QUERY` where the adapter offers it (never failing without it), `GpuCapabilities::timestamp_queries` reports it, and `EngineConfig::gpu_timing` makes the `Engine` time each frame's main pass on the GPU, reported in the new `RenderStats::gpu_main_pass_time` a few frames late and without waiting. `Renderer::write_main_pass_timestamps` writes a frame's main-pass start and end timestamps into the caller's query set, for code that drives a `Renderer` itself. The timestamps are resolved only once their frame has completed: on Metal, a pass's end timestamp resolved in its own command buffer can still hold the previous value. The Apple host does not request the feature and is unchanged.
- Benchmark: the steady-state rows also report the main pass's GPU time, and a fourth scene, 4 096 nodes with 8 meshes and 512 materials, is measured.
- Per-node immediate data (`wgpu::Features::IMMEDIATES`; `setVertexBytes`/`setFragmentBytes` on Metal): custom shaders may declare one `var<immediate>` block of up to 256 bytes, filled for each draw from `Node::immediates` (`ImmediateData`, `Node::with_immediates`, `Scene::set_node_immediates`). Enabled per device with `GpuConfig::immediate_size`; `GpuCapabilities::max_immediate_size`, `ShaderInfo::immediate_size`, `RenderStats::immediate_writes`, `shader::MAX_IMMEDIATE_SIZE` and `require_immediates` (shared device-request helper) are new. Nodes with immediate data are drawn on their own (their own instances still in one call).
- iOS host: `HostConfig::immediate_size` and `SceneClient::set_node_immediates`. C ABI: `W3DHostConfig.immediate_size` (the former `reserved` field; same size and offset, 0 keeps it off) and `w3d_node_set_immediates` (57 functions; ABI revision 1, unchanged, since both are additive). Swift: `HostConfiguration(immediateSize:)`, `Engine.setImmediates(_:of:)`, `setImmediates(bytes:of:)` and `clearImmediates(of:)`.

- Experimental MSL fragment stages and programmable blending (Metal): `Scene::add_shader_with_msl_fragment` and `ValidatedShader::with_msl_fragment` (both `unsafe`) register a shader whose vertex stage and interface come from WGSL and whose fragment stage is Metal Shading Language, passed to Metal unchecked through wgpu's passthrough shaders, so it can read the target's colour with `[[color(0)]]`. `BlendMode::Programmable` turns fixed-function blending off and draws back to front like the other blended modes. Enabled per device with `GpuConfig::passthrough_shaders` (`require_passthrough_shaders` helper); `GpuCapabilities::msl_fragment_shaders` and `shader::MSL_FRAGMENT_ENTRY` are new. The MSL resource slots are documented in the custom-rendering guide. Not supported by the iOS simulator.
- iOS host: the device enables `PASSTHROUGH_SHADERS` whenever the adapter offers it, and `SceneClient::create_shader_with_msl_fragment` (`unsafe`). C ABI: `w3d_shader_create_with_msl_fragment` (58 functions; ABI revision 1, unchanged, since it is additive) and `W3D_BLEND_MODE_PROGRAMMABLE`. Swift: `Engine.makeShader(wgsl:mslFragment:name:)` and `BlendMode.programmable`.
- Frame stages: `FrameHooks::stages` names `FrameStage`s (`BeforeMainPass`, `AfterMainPass`, `AfterFrame`; `FrameStages` set) that `FrameHooks::encode_stage` records, each into a command encoder of its own, for work that cannot share an encoder with wgpu's commands. `Renderer::encode_frame` returns the frame as `EncodedFrames` (an ordered list of command buffers for one submit); `Engine` uses it. `FrameHooks::frame_dropped` and `device_lost` are new provided methods.
- Experimental native Metal passes (Apple host): `engine_ios::NativeMetal` (an `unsafe` trait) and `NativeMetalHooks` encode Metal into frame stages through `NativePass`, which hands out render, compute and blit encoders on the stage's command buffer and ends them; native code never sees a command buffer, the queue or a drawable. `device_ready` gives the `MTLDevice`, the scene colour and output formats and `NativeMetalCaps` (Apple GPU family, tile shaders, simulator). After each stage the host checks that its command buffer was not enqueued. A failing stage drops the frame, and the scene painter removes the hooks and queues the error. `SceneClient::set_frame_hooks` installs any `FrameHooks + Send` on the host. C ABI: `w3d_engine_set_native_hooks`, `w3d_native_pass_render_encoder`, `w3d_native_pass_compute_encoder`, `w3d_native_pass_blit_encoder`, `W3DNativeHooks`, `W3DNativeDeviceInfo`, `W3DNativeFrameInfo` and `W3DNativeStage` (62 functions; ABI revision 1, unchanged, since all are additive). Swift: `NativeMetalHooks`, `NativePass`, `NativeStages` and `Engine.setNativeHooks(_:)`.
- Tile shaders and imageblocks in native Metal stages: documented (an application render pass with its own tile size, imageblock sample length and threadgroup memory, `dispatchThreadsPerTile`, implicit and explicit imageblocks) and tested on Metal (`engine-ios/tests/metal_tile.rs`). No engine API was needed.

### Changed

- Breaking for code that builds `RenderSettings` with a literal: it has the new public field `tone_mapping`. With the default (`ToneMapping::None`) frames are rendered exactly as before.
- Blended nodes sort back to front by the distance to the centre of their bounds instead of their origin (the origin still for nodes whose bounds are not used, as for culling).
- Breaking for code that builds these structs with literals: `RenderSettings`, `Node` and `RenderStats` have new public fields (`frustum_culling`, `cull`, `nodes_culled`). With the default settings, nodes outside the view now count in `nodes_culled` instead of `nodes_drawn`.
- The iOS host and the C ABI use the default settings, so they cull too; the header and the Swift API are unchanged.
- Breaking for code that builds these structs with literals: `GpuConfig`, `GpuCapabilities`, `EngineConfig` and `RenderStats` have new public fields (`timestamp_queries`, `timestamp_queries`, `gpu_timing`, `gpu_main_pass_time`).
- Breaking for code that builds these structs with literals or matches `BlendMode` exhaustively: `GpuConfig` and `GpuCapabilities` have new public fields and `BlendMode` has the new variant `Programmable`.
- Breaking for code that builds these structs with literals or matches `SceneError` exhaustively: `GpuConfig`, `GpuCapabilities`, `ShaderInfo`, `Node`, `RenderStats` and `engine_ios::HostConfig` have new public fields, and `SceneError` has the new variant `InvalidImmediateData`.
- Shader validation accepts `var<immediate>`. A shader whose immediate block the device cannot hold is reported as `ShaderError::Interface` before its module is created, and a material whose shader has no module now reports "could not be created on this device" instead of "failed to compile".
- Among draws with the same pipeline, material and mesh, nodes without immediate data now sort before nodes with it, so they still merge into one instanced draw.
- iOS demo: configures `HostConfiguration(immediateSize: 16)`, adds five beacons coloured by per-node immediate data, and its self-test now also fails on any render-thread error.
- iOS demo: on devices (not the simulator) adds a lens drawn with an MSL fragment stage and `BlendMode.programmable`; its self-test also fails if any render error was queued.
- Breaking for code that matches `RenderError` exhaustively or implements `Painter`: `RenderError` has the new variant `Hook`, and `Painter` has the new provided method `encode_all`, which the host now calls (the default pushes what `encode` returns). `Renderer::encode` refuses hooks that record stages.
- iOS host: a frame may be several command buffers, submitted by one submit or all dropped; the in-flight record margin (`ROOM`) grew from 16 to 32 because a frame with native stages in all three places commits 16 Metal command buffers instead of 8.
- Experimental APIs moved behind a Cargo feature, `experimental-metal`, off by default in `engine-render` and `engine-ios` and on by default in `engine-ffi`: `ValidatedShader::with_msl_fragment`, `Scene::add_shader_with_msl_fragment`, `SceneClient::create_shader_with_msl_fragment` and the native Metal stage API (`NativeMetal`, `NativeMetalHooks`, `NativePass`, `NativeDevice`, `NativeFrameInfo`, `NativeMetalCaps`). Rust users of these APIs must enable the feature. Experimental APIs are outside the semver guarantees. The feature only adds items: `BlendMode::Programmable`, the `GpuConfig`/`GpuCapabilities` fields, `RenderError::Hook` and frame stages exist without it. `engine-ffi` built with `--no-default-features` keeps every function, and the experimental ones return `W3D_STATUS_UNSUPPORTED` (or null). The XCFramework, the header and the Swift package are unchanged.
- iOS demo: draws a ring with native Metal in the `AfterFrame` stage and, on GPUs with tile shaders, pixelates a disc of the scene with a tile kernel in the `AfterMainPass` stage; its self-test gains a `native-pass` step (which requires the tile kernel to have run where tile shaders exist) and checks that the overlay still draws at the end.

## 0.1.1 - 2026-12-15

Tagged `v0.1.1` with a prebuilt `WGPU3DEngineFFI` XCFramework (C ABI revision 1, unchanged; the Swift API is unchanged). The Rust crates' public API changes with the `wgpu` 31 upgrade, because `wgpu` types appear in it.

### Changed

- Upgraded `wgpu` and `naga` from `30.0.2` to `31.0.1` (`engine-ios` exact pin updated to `=31.0.1`; `Cargo.lock` retains `ordered-float` 5.4.0 and `image` 0.25.9 so the declared MSRV of 1.87 holds; `engine-ios` ledger updated to keep queue-owned `PendingWrites` command buffers activated by `wgpu` 31 buffer tail zero-initialisation across dropped frames; the Apple host now commits 8 Metal command buffers per presented frame due to `wgpu-core`'s hoisted-barrier `PendingWrites Transit` buffer).
- Switched `winit` in `examples` to `default-features = false` with `wayland-csd-adwaita-notitle`, removing `ab_glyph`/`ttf-parser` and resolving `RUSTSEC-2026-0192`.

### Fixed

- iOS simulator: creating the Metal device no longer aborts the process. `wgpu-hal` 31.0.1 runs a render indirect-command-buffer probe that the simulator's Metal rejects with a failed assertion (`-[MTLSimDevice newIndirectCommandBufferWithDescriptor:maxCommandCount:options:]`, "not supported in the simulator"). The workspace now builds `wgpu-hal` from `vendor/wgpu-hal`: the published 31.0.1 crate plus the two-line upstream fix [gfx-rs/wgpu#11209](https://github.com/gfx-rs/wgpu/pull/11209), which skips the probe on simulator targets only. The copy is temporary and will be removed once a crates.io release contains the fix; see [vendor/README.md](vendor/README.md). macOS and iOS device builds are unaffected.

## 0.1.0 - 2026-12-15

Initial release. Tagged `v0.1.0` with a prebuilt `WGPU3DEngineFFI` XCFramework (C ABI revision 1) and `THIRD-PARTY-LICENSES.txt` for Swift Package Manager consumers; the Rust crates are not published on crates.io.

### Added

- `engine-core`: platform-independent math and data (right-handed, +Y up, depth 0..1): transforms, bounds, rays, camera and projections, `OrbitController`, coordinate-system conversion, colours, lights, vertex layouts, `MeshData` and `MeshBuilder`, procedural primitives, CPU images, the `ModelLoader` trait, an optional glTF loader (`gltf` feature) and the `FrameScheduler`.
- `MeshData::bounds_transformed(&Mat4) -> Option<Aabb>`: exact bounds of the transformed vertices.
- `engine-render`: wgpu renderer. Device-free `Scene` with generational handles; `Renderer` with an encode/upload split that never touches the queue while encoding; `UploadQueue`; built-in unlit and Lambert materials; custom WGSL materials validated on the CPU, custom vertex attributes, application storage buffers and raw bind groups; instancing and draw batching; alpha, premultiplied and additive blending; transient MSAA and depth attachments; frame hooks, fullscreen post-processing passes (`FullscreenPass::draw_to_output`, `prepare`, `formats`, `pipeline`, `bind_group`, `bind_groups_created`, `FULLSCREEN_OUTPUT_WGSL`) and compute tasks; `Engine` (`config`, `render_mode`, `time`, `set_time`, `hooks::<T>`, `hooks_mut::<T>`, `take_hooks`, `image_target`, `release_image_target`, `trim`, `maintain`) with continuous and on-demand rendering, pacing, headless and offscreen rendering, readback, and device-loss and surface-loss recovery; `FrameContext::scene_color_generation`; `Scene::mark_changed` and comparing resource setters.
- `engine-ios`: Apple host for a `CAMetalLayer` with one render thread, an admission gate for all GPU work, an observed Metal command queue so that surfaces are released only after the GPU work is proven finished, a `Painter` trait and a scene painter driven from the UI thread.
- `engine-ffi`: crate and C header (`include/w3d_engine.h`, ABI revision 1) for the C ABI, with a header-conformance test.
- Swift package `WGPU3DEngine` (iOS 15.0, macOS 12.0) over the C ABI: `Engine` scene API, `EngineView` (SwiftUI) and `EngineUIView` (UIKit), a lifecycle observer, a surface reaper, status and diagnostics. See [docs/swift-integration.md](docs/swift-integration.md).
- `tools/build/build-xcframework.sh` and `tools/release/` (`third-party-licenses.sh`, `prepare-release.sh`, `verify-release.sh`): builds the `WGPU3DEngineFFI` XCFramework (iOS device, iOS simulator, macOS arm64) with embedded licence notices; `main` keeps the local-path target for contributors while tagged releases point at the prebuilt release archive.
- iOS demo app in `examples/ios-demo`: scene, custom shader, gestures, diagnostics overlay and log, and a built-in self-test.
- [docs/verification.md](docs/verification.md): record of what was run and on which machines (453 Rust tests passing with real Metal on macOS, verified on Rust 1.98.1 and MSRV 1.87.0 with `--locked`).
- Examples: `triangle`, `textured-cube`, `mesh-viewer`, `custom-shader`, `offscreen-rendering`, `on-demand-rendering` and `benchmark`.
- Documentation, GitHub Actions workflow (including the `msrv` job on macOS and Ubuntu), and `cargo-deny` configuration.

### Changed

- `engine_render::RenderStats` carries `encode_time` and `submit_time` (distinct from `engine_core::FrameStats`).
- `Renderer::sample_count() -> Option<u32>` and `Renderer::resolve_sample_count(&mut self, &Device, TextureFormat) -> u32`; `Engine::sample_count()` is valid before the first frame.
- `FrameHooks` requires `Any` (`'static`).
- `FullscreenPass` owns sRGB output encoding, caches pipelines per output format (`formats()`, `pipeline(format)`), uses `fullscreen_output(linear_colour)` (`FULLSCREEN_OUTPUT_WGSL`), and takes `(device, encoder, view, format, groups, clear)` in `draw`.
- `Scene` setters (`set_camera`, `set_ambient`, `set_directional`, `set_clear_color`, `set_retention`, `set_node_transform`, `set_material`, `update_buffer`, `update_mesh_vertices`) compare against the current value, skip the revision bump when equal and return whether anything changed (`bool` or `Result<bool, _>`); `_mut` accessors always mark the scene changed.
- Headless rendering (`Engine::render_to`, `render_to_image`) renders at the engine time, reuses `render_to_image`'s offscreen target, and polls the device; `Engine::render_frame` sets the time only when it renders a frame.
- `Aabb::transformed` is documented as conservative.
- `Cargo.lock` pins `ordered-float` to 5.4.0 and `image` to 0.25.9 so the declared MSRV of 1.87 holds.
- Internal restructuring (no public Rust or C API change): split the largest source files (`engine-core`'s `mesh`, `engine-render`'s `renderer` and `scene`, `engine-ios`'s `gate` and `scene_client`, and `engine-ffi`'s `scene`) into submodules, with recursive source-scan and header-conformance tests.

### Known limitations

See [docs/roadmap.md](docs/roadmap.md).
