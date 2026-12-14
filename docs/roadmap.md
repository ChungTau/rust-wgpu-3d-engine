# Roadmap and known limitations

The engine is at version 0.1.0 and pre-1.0: APIs may change between minor versions. This page lists what is known to be missing or rough. It is a list of limitations, not a schedule; nothing here is promised.

## Scope

The engine renders. It has no entity-component system, scripting, physics or animation, and will not grow them. Applications attach their own meaning to geometry and drive the scene from their own code. Features that fit the rendering-only scope can be added; see [CONTRIBUTING.md](../CONTRIBUTING.md).

Not implemented today:

- shadows, physically based materials, skinning and morph targets. Built-in lighting is Lambert with one directional and one ambient light. These are not planned as built-in features; custom shaders ([custom-rendering.md](custom-rendering.md)) can implement them in application code. Whether any of them belongs in the engine in the future is open.
- frustum or occlusion culling. Every visible node is drawn. Use `Node::visible` and the bounds helpers in your own code.
- hierarchy of nodes. Nodes are flat.
- glTF animation, skins and external buffers. The loader reads static geometry and embedded (data URI) buffers only; external references are rejected with `AssetError::ExternalReference`.

## Platform status

- **macOS (Apple silicon):** verified by the automated tests, including the GPU tests, and by running every example. Intel Macs have not been tried.
- **iOS simulator and device:** see [swift-integration.md](swift-integration.md). The lifecycle logic is covered by unit tests with injected time and by a window-less Metal layer on macOS, which is not evidence of behaviour on iOS itself.
- **Linux, Windows, Android, Web:** other platforms are not runtime-tested. Linux compiles (`cargo check` of the library crates); nothing has been run there, and the build uses wgpu, which supports those backends, but this project has not exercised them. `engine-core` also checks for `wasm32-unknown-unknown`.
- **Not on crates.io.** Use a git dependency ([getting-started.md](getting-started.md#using-the-crates-as-dependencies)).
- **MSRV.** `rust-version = 1.87` is declared in the workspace manifest, but CI builds with the pinned toolchain only; the declared MSRV is not checked.

## Apple host

- **One attached surface per process.** The host has a single render thread and one attached generation. Two views cannot be shown at the same time.
- **wgpu is pinned to an exact version (`=30.0.2`) in the Apple host.** The host depends on wgpu-hal internals: it substitutes an observing object for the Metal command queue that wgpu-hal uses, in order to prove GPU completion. Upgrading wgpu means redoing that integration. A checklist is at the top of `crates/engine-ios/src/observer.rs`, and a test fails unless the resolved wgpu version is the pinned one, so an accidental upgrade cannot pass CI unnoticed.
- `panic = "unwind"` is required in the application's profile; the crate refuses `abort`.

## Rough edges

These are behaviours that work as designed but are likely to surprise:

- **The effective MSAA sample count is unknown before the first frame.** Requested samples are stepped down if the device rejects the format; `Renderer::effective_sample_count()` returns 0 until a frame has been encoded.
- **`Engine::render_to_image` does not advance frame time.** It renders immediately and does not call `set_time`, so time-dependent shaders see the time of the last `render_frame`. It also allocates a new `OffscreenTarget` per call; hold your own target and use `render_to` for repeated renders.
- **Installed frame hooks cannot be accessed again.** `set_hooks` takes ownership. Share state through `Rc`/`Arc` handles, and call `request_frame` after changing it in on-demand mode: hook state changes are not scene changes.
- **Post passes handle sRGB themselves.** A `FullscreenPass` writing to a non-sRGB output must encode the colour in its shader; the built-in `encode_output` helper is not applied for you.
- **No encode/submit timing split in `FrameStats`.** The statistics count draws, instances and resources; they do not time the CPU encode and the GPU submission. Measure around your own calls.
- **Headless continuous loops must poll the device themselves.** Without a surface there is no presentation to pace the loop or to drive wgpu's completion callbacks; call `device.poll` yourself when rendering continuously without reading pixels back.
- **`camera_mut`, `node_mut` and `material_mut` always bump the scene revision,** whether or not you change anything, so calling them every frame defeats on-demand rendering. Use the specific setters (`set_node_transform`, ...) or only call them when something changed.
- **Two types called `FrameStats`.** `engine_core::FrameStats` (scheduler statistics) and `engine_render::FrameStats` (per-frame render statistics) share a name; the prelude exports the render one.
- **`Aabb::transformed` is conservative.** It returns the axis-aligned box that encloses the transformed box, which can be larger than the tightest box for rotated content. Compute bounds from the vertices if you need a tight fit.

## Documentation and measurements

- Performance numbers exist for one macOS machine only; iOS simulator and device numbers have not been measured ([performance.md](performance.md)).
- The Swift package and C ABI are documented separately in [swift-integration.md](swift-integration.md).
