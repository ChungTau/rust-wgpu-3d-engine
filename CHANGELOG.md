# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html). Before 1.0, minor versions may contain breaking changes.

## Unreleased

### Changed

- **Breaking:** `engine_render::FrameStats` is renamed to `RenderStats` (also in the prelude) and has two new fields, `encode_time` and `submit_time`. `engine_core::FrameStats`, the scheduler's statistics, is unchanged.
- **Breaking:** `Renderer::effective_sample_count()` is replaced by `Renderer::sample_count() -> Option<u32>` and `Renderer::resolve_sample_count(&mut self, &Device, TextureFormat) -> u32`. `Engine::sample_count()` is valid before the first frame.
- **Breaking:** `FrameHooks` now requires `Any` (hooks must be `'static`).
- **Breaking:** `FullscreenPass` owns the sRGB output encoding and keeps one pipeline per output format. Fragment shaders return `fullscreen_output(linear_colour)` (`FULLSCREEN_OUTPUT_WGSL`) instead of defining their own constant, and `FullscreenPass::draw` takes the device and the target format: `draw(device, encoder, view, format, groups, clear) -> Result<(), ShaderError>`. `bind_group_layout(index)` returns `Option<&BindGroupLayout>`, `format()` is replaced by `formats()` and `pipeline()` by `pipeline(format)`.
- `Scene` setters compare the new value with the current one, skip the revision bump for an equal value and return whether anything changed (`set_camera`, `set_ambient`, `set_directional`, `set_clear_color`, `set_retention`, `set_node_transform`, `set_material`, `update_buffer`, `update_mesh_vertices`); their return types changed accordingly (`bool` or `Result<bool, _>`). The `_mut` accessors still always mark the scene changed.
- Headless rendering (`Engine::render_to`, `render_to_image`) renders at the engine time. `Engine::render_frame` sets the time only when it renders a frame. `render_to_image` keeps and reuses its offscreen target, and headless submissions poll the device.
- `Aabb::transformed` is documented as conservative.
- `Cargo.lock` pins `ordered-float` to 5.4.0 and `image` to 0.25.9. Their newer releases need Rust 1.90 and 1.88, which would break the declared MSRV.
- The `custom-shader`, `mesh-viewer` and `benchmark` examples and their READMEs follow the API changes.
- Internal restructuring (no public Rust or C API change): split the largest source files (`engine-core`'s `mesh`, `engine-render`'s `renderer` and `scene`, `engine-ios`'s `gate` and `scene_client`, and `engine-ffi`'s `scene`) into submodules, and updated the source-scan and header-conformance tests to walk submodules recursively.

### Added

- `Engine::config`, `render_mode`, `time`, `set_time`, `hooks::<T>`, `hooks_mut::<T>` (requests a frame), `take_hooks`, `image_target`, `release_image_target`, `trim` and `maintain`.
- `FrameContext::scene_color_generation`, an identity for the scene colour view that lets a hook cache a bind group.
- `FullscreenPass::draw_to_output`, `prepare`, `formats`, `pipeline`, `bind_group` (cached bind group under a key) and `bind_groups_created`; `FULLSCREEN_OUTPUT_WGSL`.
- `Scene::mark_changed`, `set_node`, `set_node_tint`, `set_node_visible`, `set_node_mesh`, `set_node_material`, `set_node_instances`, `set_material_color`, `set_material_params`, `set_material_texture` and `set_material_render_state`.
- `MeshData::bounds_transformed(&Mat4) -> Option<Aabb>`: exact bounds of the transformed vertices.
- The declared minimum supported Rust version, 1.87, is verified: with the pinned `ordered-float` and `image`, `cargo check --workspace --all-targets --locked` passes on Rust 1.87.0 for macOS and `x86_64-unknown-linux-gnu`, and the `gltf` feature and `aarch64-apple-ios` check as well. A CI job (`msrv`) runs the workspace and `gltf` checks on macOS and Ubuntu. See [docs/verification.md](docs/verification.md).
- More GPU integration tests (39 in five files, previously 30 in four); the suite now has 448 tests.

### Removed

- `Renderer::effective_sample_count` (see `sample_count` and `resolve_sample_count`).

## 0.1.0 - 2026-12-14

Initial version. Not published: no release tag, crates.io package or prebuilt binary exists.

### Added

- `engine-core`: platform-independent math and data (right-handed, +Y up, depth 0..1): transforms, bounds, rays, camera and projections, `OrbitController`, coordinate-system conversion, colours, lights, vertex layouts, `MeshData` and `MeshBuilder`, procedural primitives, CPU images, the `ModelLoader` trait, an optional glTF loader (`gltf` feature) and the `FrameScheduler`.
- `engine-render`: wgpu renderer. Device-free `Scene` with generational handles; `Renderer` with an encode/upload split that never touches the queue while encoding; `UploadQueue`; built-in unlit and Lambert materials; custom WGSL materials validated on the CPU, custom vertex attributes, application storage buffers and raw bind groups; instancing and draw batching; alpha, premultiplied and additive blending; transient MSAA and depth attachments; frame hooks, fullscreen post-processing passes and compute tasks; `Engine` with continuous and on-demand rendering, pacing, headless and offscreen rendering, readback, and device-loss and surface-loss recovery.
- `engine-ios`: Apple host for a `CAMetalLayer` with one render thread, an admission gate for all GPU work, an observed Metal command queue so that surfaces are released only after the GPU work is proven finished, a `Painter` trait and a scene painter driven from the UI thread.
- `engine-ffi`: crate and C header (`include/w3d_engine.h`, ABI revision 1) for the C ABI, with a header-conformance test.
- Swift package `WGPU3DEngine` (iOS 15.0, macOS 12.0) over the C ABI: `Engine` scene API, `EngineView` (SwiftUI) and `EngineUIView` (UIKit), a lifecycle observer, a surface reaper, status and diagnostics. See [docs/swift-integration.md](docs/swift-integration.md).
- `tools/build/build-xcframework.sh`: builds the `WGPU3DEngineFFI` XCFramework (iOS device, iOS simulator, macOS arm64) that the Swift package links. The binary is not committed.
- iOS demo app in `examples/ios-demo`: scene, custom shader, gestures, diagnostics overlay and log, and a built-in self-test.
- [docs/verification.md](docs/verification.md): record of what was run and on which machines.
- Examples: `triangle`, `textured-cube`, `mesh-viewer`, `custom-shader`, `offscreen-rendering`, `on-demand-rendering` and `benchmark`.
- Documentation, GitHub Actions workflow, and `cargo-deny` configuration.

### Known limitations

See [docs/roadmap.md](docs/roadmap.md).
