# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html). Before 1.0, minor versions may contain breaking changes.

## [Unreleased]

## [0.1.0] - 2026-12-14

Initial release.

### Added

- `engine-core`: platform-independent math and data (right-handed, +Y up, depth 0..1): transforms, bounds, rays, camera and projections, `OrbitController`, coordinate-system conversion, colours, lights, vertex layouts, `MeshData` and `MeshBuilder`, procedural primitives, CPU images, the `ModelLoader` trait, an optional glTF loader (`gltf` feature) and the `FrameScheduler`.
- `engine-render`: wgpu renderer. Device-free `Scene` with generational handles; `Renderer` with an encode/upload split that never touches the queue while encoding; `UploadQueue`; built-in unlit and Lambert materials; custom WGSL materials validated on the CPU, custom vertex attributes, application storage buffers and raw bind groups; instancing and draw batching; alpha, premultiplied and additive blending; transient MSAA and depth attachments; frame hooks, fullscreen post-processing passes and compute tasks; `Engine` with continuous and on-demand rendering, pacing, headless and offscreen rendering, readback, and device-loss and surface-loss recovery.
- `engine-ios`: Apple host for a `CAMetalLayer` with one render thread, an admission gate for all GPU work, an observed Metal command queue so that surfaces are released only after the GPU work is proven finished, a `Painter` trait and a scene painter driven from the UI thread.
- `engine-ffi`: crate and C header (`include/w3d_engine.h`, ABI revision 1) for the C ABI.
- Examples: `triangle`, `textured-cube`, `mesh-viewer`, `custom-shader`, `offscreen-rendering`, `on-demand-rendering` and `benchmark`.
- Documentation, GitHub Actions workflow, and `cargo-deny` configuration.

### Known limitations

See [docs/roadmap.md](docs/roadmap.md).

[Unreleased]: https://github.com/ChungTau/rust-wgpu-3d-engine/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/ChungTau/rust-wgpu-3d-engine/releases/tag/v0.1.0
