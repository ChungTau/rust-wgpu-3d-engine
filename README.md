# rust-wgpu-3d-engine

A lightweight, modular 3D rendering engine built with Rust and wgpu, with native platform integration and extensible rendering pipelines.

The engine renders scenes and includes offline tools for preparing local assets. A scene is plain data (meshes, textures, materials, nodes, a camera, lights) that is edited on any thread and realised on a GPU device by a renderer. The renderer records commands and stages every buffer and texture write without touching the GPU queue, so a host can gate all queue access. This is what makes the Apple-platform host (iOS and macOS, `CAMetalLayer`) possible.

| | | |
|:---:|:---:|:---:|
| ![triangle](docs/images/triangle.png) | ![textured cube](docs/images/textured-cube.png) | ![mesh viewer](docs/images/mesh-viewer.png) |
| `triangle` | `textured-cube` | `mesh-viewer` |
| ![custom shader](docs/images/custom-shader.png) | ![offscreen rendering](docs/images/offscreen.png) | ![on-demand rendering](docs/images/on-demand.png) |
| `custom-shader` | `offscreen-rendering` | `on-demand-rendering` |

The images are output of the examples (960x640).

<p>
  <img src="docs/images/ios-demo-simulator.png" width="240" alt="iOS demo app running in the iOS simulator">
  <br>iOS simulator screenshot of the demo app in <a href="examples/ios-demo">examples/ios-demo</a>.
</p>

## Features

- **Scene model**: a device-free, `Send` `Scene` with generational handles. Stale handles are rejected, never reused for another resource.
- **Geometry**: meshes with arbitrary interleaved vertex layouts, application-defined vertex attributes, procedural primitives (triangle, quad, plane, cube, cuboid, UV sphere, cylinder, torus), normal and tangent generation, instanced nodes. Static glTF 2.0 geometry and metallic-roughness materials through the optional `gltf` feature.
- **Asset streaming** uses [local files, memory or a custom source](docs/streaming.md). A bounded worker reads priority requests, and the renderer tracks CPU, staging and GPU budgets. [Texture streaming](docs/texture-streaming.md) starts with coarse mip levels and uploads compatible ASTC, BC or ETC2 blocks directly as coverage grows.
- **[Geometry streaming](docs/geometry-streaming.md)** loads static mesh pages on demand. Supply authored detail levels to draw a coarse model first. Each group of finer pages replaces its parent only when the group is complete.
- **[GPU-driven drawing](docs/gpu-driven-rendering.md)** can cull meshlets and issue indexed indirect draws for opaque paged geometry. The desktop engine can also use GPU feedback to request missing detail. Direct drawing stays the default.
- **[Visibility buffer](docs/visibility-buffer.md)** records which triangle is visible at each pixel, then shades it from the original geometry and streamed texture. This optional Rust path supports single-sample opaque PBR scenes and keeps forward rendering as the fallback.
- **[Static Unlit meshes](docs/swift-integration.md#compact-static-unlit-meshes)** can omit unused vertex attributes for immutable triangle geometry. Opt in from the Rust Apple scene client, C or Swift. The mesh requires built-in Unlit materials.
- **[Architectural rendering](docs/mobile-rendering.md)** adds offline planar city proxies and baked UV1 lighting, optional view-space light culling, and controls for shadow reuse, glass, fog and post-processing. Rust frame and resource diagnostics show which paths ran and where the renderer fell back. Compatible opaque Unlit draws can share parameters and defer individual uniform buffers until a fallback needs them.
- **Materials** support built-in Unlit, Lambert and metallic-roughness PBR shaders, four public texture slots, alpha testing, culling, depth state and back-to-front sorting for blended surfaces. Apple GPUs also support experimental order-independent transparency. The [built-in Unlit path](docs/performance.md#unlit-material-bindings-on-metal) binds just the parameters, base texture and sampler when no extra binding group is needed. Custom WGSL shaders keep the full material layout and pass CPU validation with naga. Applications can provide storage buffers or a raw bind group.
- **Lighting** includes one directional light with optional filtered shadows, up to 16 point and spot lights per frame with optional shadows, or up to 256 with tiled light culling. Scenes can use ambient lighting and image-based lighting from a sky gradient or an equirectangular image. PBR supports normal maps, occlusion, emission and glTF materials.
- **Rendering**: MSAA and depth, HDR rendering with tone mapping (Reinhard, an ACES fit, Khronos PBR Neutral), exposure and bloom, a skybox, screen-space ambient occlusion, an optional depth prepass, frustum culling of nodes with built-in shaders, optional GPU occlusion culling (two-phase, against a depth pyramid, with indirect draws), distance-based levels of detail, draw-list sorting and batching, offscreen targets with pixel readback, surface presentation. Each frame reports which optional features it actually ran and why a requested one did not (`Engine::effective_features`; C `w3d_engine_effective_render_features`, Swift `Engine.effectiveRenderFeatures`).
- **Extension points**: frame hooks that run inside the frame's command encoder, a fullscreen-pass helper for post-processing, a compute-task helper, and custom painters on the Apple host. Hooks and painters are restricted by default: they create resources, record and stage writes through opaque `engine_render::ext` handles and are never given a device, a queue or any wgpu object that leads to one. Raw wgpu takes `unsafe` (`FrameContext::trusted`), and that code, like native Metal stages, is trusted and outside the host's guarantees (see [Extension tiers](docs/architecture.md#extension-tiers)).
- **Scheduling**: continuous or on-demand rendering with optional frame-rate pacing. An unchanged scene in on-demand mode submits no GPU work. On the Apple host this holds per engine: a change that leaves a scene as it was draws nothing, and editing one engine (attached or not) never makes another engine's idle view draw.
- **Resilience**: device-loss recovery from the scene's CPU copies, surface-loss handling, errors reported as values instead of panics.
- **Math and camera**: transforms, bounds, rays, a perspective/orthographic camera with unprojection and picking rays, an orbit controller driven by plain deltas, coordinate-system conversion, linear colours with sRGB conversion.
- **Apple host** (`engine-ios`): a threaded `CAMetalLayer` host with an admission gate for all GPU submission and an observed Metal command queue that proves GPU work completed before a surface is released.

## Scope and non-goals

Applications own scene behaviour, simulation and animation. The engine includes a local asset compiler and a renderer. It has no editor, entity-component system, scripting runtime, physics, audio, skeletal animation or morph targets.

Built-in rendering stays on the wgpu path, with optional Apple native extension stages. Applications can add [post-processing and compute work through frame hooks](docs/custom-rendering.md). [Known limitations](docs/roadmap.md) include skeletal animation and morph targets.

## Crates

| Crate | Role |
|---|---|
| [`engine-core`](crates/engine-core) | Platform-independent, GPU-free (`#![forbid(unsafe_code)]`): transforms, bounds, rays, coordinate conversion, `Camera` and `Projection`, `OrbitController`, colours, lights, `VertexLayout`, `MeshData`, `MeshBuilder`, primitives, `ImageData`, the `ModelLoader` trait, an optional glTF loader, `FrameScheduler`. |
| [`engine-render`](crates/engine-render) | The wgpu renderer: `Scene`, `Renderer`, `UploadQueue`, `Material`, frame hooks and the restricted extension API (`ext`), `FullscreenPass`, `ComputeTask`, `OffscreenTarget`, `GpuContext`, `RenderSurface` and the `Engine` facade. Shaders live in [`shaders/`](shaders). |
| [`engine-ios`](crates/engine-ios) | Threaded surface host for Apple platforms: render thread, admission gate, observed Metal command queue, device-loss handling, the `Painter` trait and a painter that draws an `engine-render` scene. |
| [`engine-ffi`](crates/engine-ffi) | C ABI (`w3d_*`) over the host, declared in [`include/w3d_engine.h`](include/w3d_engine.h). |
| [Swift package](Package.swift) | `WGPU3DEngine`: Swift wrapper over the C ABI, with SwiftUI and UIKit views ([`swift/`](swift)). |
| [`examples`](examples) | Desktop examples and the benchmark tool (not published). |

Dependency direction: `engine-core` <- `engine-render` <- `engine-ios` <- `engine-ffi` <- Swift package. The C ABI and the Swift package, and the integration steps, are in [docs/swift-integration.md](docs/swift-integration.md). The layering is explained in [docs/architecture.md](docs/architecture.md).

The crates are not published on crates.io; use them as git or path dependencies (see [docs/getting-started.md](docs/getting-started.md)).

### Cargo features

| Crate | Feature | Default | Enables |
|---|---|---|---|
| `engine-core` | `gltf` | off | `GltfLoader` for static glTF 2.0 geometry. |
| `engine-render` | `experimental-metal` | off | Shaders with a Metal Shading Language fragment stage (programmable blending), and order-independent transparency. |
| `engine-ios` | `experimental-metal` | off | The above, plus native Metal frame stages (`NativeMetal`), including tile shaders and imageblocks. |
| `engine-ffi` | `experimental-metal` | **on** | Both of the above behind the C ABI. Both feature configurations use the same ABI 1 header. What a build has compiled in is `w3d_library_capabilities()` (Swift `EngineHost.capabilities`), and an entry point whose capability is missing answers as the [capability table](docs/getting-started.md#capabilities-of-a-build) says (for MSL fragment stages, also in the iOS simulator). Whether a requested render feature ran in a frame, and why not, is `w3d_engine_effective_render_features` (Swift `Engine.effectiveRenderFeatures`). |

Experimental features are outside the semver guarantees: their APIs may change or go away in any release. Everything else, including per-node immediate data, frame stages and `BlendMode::Programmable`, is available without them. See [Experimental features](docs/getting-started.md#experimental-features).

## Quick start

```sh
git clone https://github.com/ChungTau/rust-wgpu-3d-engine
cd rust-wgpu-3d-engine
cargo run -p engine-examples --bin triangle
```

The toolchain is pinned by [`rust-toolchain.toml`](rust-toolchain.toml); rustup installs it on first use. The workspace uses the Rust 2024 edition, and the minimum supported Rust version is 1.100.1 (`rust-version` in the manifest), the same as the pinned toolchain. A GPU with Metal, Vulkan or DirectX 12 support is required to run the examples.

A headless program that renders a cube and reads the pixels back, using `engine-render` as a dependency:

```rust
use engine_render::prelude::*;

fn main() -> Result<(), RenderError> {
    let mut engine = Engine::new_headless(&GpuConfig::default(), EngineConfig::default())?;

    let scene = engine.scene_mut();
    let mesh = scene.add_mesh(primitives::cube(1.0))?;
    let material = scene.add_material(Material::lit(Color::rgb(0.8, 0.3, 0.2)))?;
    scene.add_node(Node::new(mesh, material));
    scene.set_camera(Camera::default().looking_at(Vec3::new(2.0, 2.0, 3.0), Vec3::ZERO, Vec3::Y));

    let image = engine.render_to_image(256, 256)?;
    println!("{}x{}, centre pixel {:?}", image.width, image.height, image.get_pixel(128, 128));
    Ok(())
}
```

A windowed program with winit is in [docs/getting-started.md](docs/getting-started.md).

### iOS / Swift

The engine is available to Swift apps through the `WGPU3DEngine` package, which wraps the C ABI:

- **App consumers (prebuilt XCFramework, no Rust toolchain needed):** add the repository by URL in Xcode or `Package.swift` pinned to a release version (for example `.upToNextMinor(from: "0.1.1")`). Tagged releases download the checksummed `WGPU3DEngineFFI` XCFramework from the GitHub release.
- **Contributors (`main`):** on `main`, `Package.swift` uses a local XCFramework path so Rust changes take effect immediately. Build it locally and add the checkout as a local package:

```sh
tools/build/build-xcframework.sh     # needs Xcode and the Rust iOS targets
```

The archives are not stripped by default (stripped ones failed to link with Xcode 27.2), and the script ends by linking a minimal C, C++ and Swift client against every slice (`tools/build/link-matrix.sh`); see [Building the XCFramework](docs/swift-integration.md#building-the-xcframework).

Then show a scene:

```swift
let engine = try Engine()
let mesh = try engine.makeMesh(.box(width: 1, height: 1, depth: 1))
let material = try engine.makeMaterial(.lit(color: [0.8, 0.3, 0.2, 1]))
_ = try engine.makeNode(mesh: mesh, material: material)
try engine.setOrbit(target: [0, 0, 0], distance: 4, yaw: 0.6, pitch: 0.4)
// SwiftUI: EngineView(engine: engine)    UIKit: EngineUIView(engine: engine)
```

Requirements, a full SwiftUI and UIKit example, lifecycle rules and the C ABI are in [docs/swift-integration.md](docs/swift-integration.md). A working app is in [`examples/ios-demo`](examples/ios-demo). The [typed renderer profile and cadence controls](docs/swift-integration.md#renderer-profiles-and-cadence) let an app opt in to settings such as single sampling, directional shadows, half-resolution ambient occlusion, capped bloom and a fixed 30 Hz target. Query the effective revision and frame evidence after applying a profile.

### Architectural scene evidence

On one iPhone 18 Pro, the same signed Rust Release app rendered an all-resident 23-mesh IFC workload at 1208 × 2624 and 4× MSAA. With compact Unlit meshes, the median sampled process peak fell from 377.27 to 197.74 MiB across three paired runs. The three checked views matched byte for byte. The measurements cover one workload, at 1 Hz over 30 seconds per launch. The separate historical Unreal comparison and lit image-gate outcomes are listed in the [device benchmark results](benchmarks/unreal-ios/README.md#device-checkpoint-results).

### Upgrading an existing scene

- Renderers that share a scene now catch up on storage-buffer and dynamic vertex edits independently. Keep [CPU copies](docs/resource-lifecycle.md#retention) when a renderer may fall behind.
- The glTF importer generates flat normals for triangles that lack them. This can change shading and vertex counts. Supply authored normals for smooth surfaces.
- On Apple platforms, hidden and zero-sized views pause display ticks and `onFrame`. A visible view with a drawable size resumes. Keep simulation work that must continue independently of presentation outside that callback.

See the [measured results](docs/performance.md#measured-results) for upload bytes, allocation costs and timing controls, and the [changelog](CHANGELOG.md#unreleased) for migration details.

### Try texture streaming

This headless example creates a small pack and renders it through a deliberately slow source. It needs a GPU and the locked Cargo dependencies in your local cache. The sample supplies its own texture data.

```sh
work=$(mktemp -d)
cargo run --locked --offline -p engine-render --example cooked_streaming -- \
  --write-fixture "$work/example.pack"
cargo run --locked --offline -p engine-render --example cooked_streaming -- \
  --pack "$work/example.pack" --asset 5237 --revision 1 \
  --source slow --mode raw --first-near --frames 0
```

Look for five textures progressing from 60×60 to 240×240 as the camera approaches. The `idle` row should show zero additional reads, submissions and wakes. The `unload` row reports the remaining GPU and staging bytes. `--frames 0` skips the steady-state timing batch. The example still draws the camera sequence. For a comparison on your GPU, repeat the second command with `--mode auto` and check the selected format for each texture.

For your own model, [compile a glTF or GLB](docs/texture-streaming.md#try-an-authored-scene) into a new directory. The compiler keeps the originals, builds mip levels by material use and writes a quality report. Native compressed encoding uses Xcode’s TextureConverter on macOS. Automatic selection can fall back to uncompressed data. [Playback](docs/texture-streaming.md#play-the-pack) uses the asset and revision printed by `inspect`. By default, installation loads static geometry and streams texture detail as needed. To prepare independently readable meshlets or supply authored detail levels, follow the [paged geometry example](docs/geometry-streaming.md#build-and-check-an-example).

Streaming is opt-in through [Rust on desktop and Apple platforms](docs/texture-streaming.md#load-through-a-host). Existing applications keep the default wgpu path and the Swift and C ABI at revision 1.

### Try geometry streaming

Build a three-level pack and render a close view using a deliberately slow source. This example needs a GPU and a local Cargo cache. It creates the source model and textures in a temporary directory.

```sh
export CARGO_NET_OFFLINE=true
work=$(mktemp -d)
cargo run --locked --offline -p engine-examples --features gltf --bin texture-compiler -- \
  fixture --size tiny --geometry paged --out "$work/source"
cargo run --locked --offline -p engine-examples --features gltf --bin texture-compiler -- \
  compile "$work/source/fine.gltf" --geometry paged --target raw \
  --coarse coarse.gltf --splits coarse.splits \
  --coarse middle.gltf --splits middle.splits --out "$work/model"
cargo run --locked --offline -p engine-render --example geometry_streaming -- \
  "$work/model/asset.pack" --mode paged --source slow --trace fixed-near \
  --size 640x480 --height 2.2 --center 1,0.5,0 --lod-bias 16 --out "$work/view"
```

Open `$work/view/fixed-near.png` and look for `first-complete-root-draw` in the log. Each `cut` row reports the pages and triangles selected for one mesh. To follow a moving camera, try the [six-view trace](docs/geometry-streaming.md#play-a-pack) on the same pack. For a single model with no authored levels, paging preserves the source triangles and needs every root page before drawing.

For a larger model, compare the [bytes read, uploaded and drawn](docs/verification.md#geometry-content-reads) at different distances. A distant camera can skip finer levels. If the whole model fits and most placements need the same detail, try an ordinary pack first. The [side-by-side measurements](docs/performance.md#when-paging-costs-more) show how extra draws and retained parent pages affect CPU time and memory. See [how to size a session](docs/geometry-streaming.md#how-the-renderer-chooses-detail) if an asset stays at its starting level.

### Cull ranges within large static meshes

Rust applications can opt in to frustum culling within eligible static meshes with `Renderer::set_static_range_draw_cap`. Enable it before the first upload when the scene releases CPU mesh data.

```rust
renderer.set_static_range_draw_cap(std::num::NonZeroUsize::new(32));
```

The renderer can submit fewer triangles at the cost of additional draw calls. The cap budgets sorted main-colour mesh draws before material-table batching. If the budget is too small for a range plan, the renderer keeps the original draws. Pass `None` to restore the default. See [static mesh range culling](docs/performance.md#static-mesh-range-culling) for eligibility.

### Try GPU-driven drawing

Reuse the pack and camera from [the geometry example](#try-geometry-streaming) in the same shell. This check needs compute shaders and indexed indirect drawing.

```sh
cargo run --locked --offline -p engine-render --example cluster_streaming -- \
  "$work/model/asset.pack" --mode indirect --require-effective indirect \
  --feedback cpu --geometry paged --trace fixed-near --size 640x480 \
  --height 2.2 --center 1,0.5,0 --lod-bias 16 --out "$work/indirect"
cmp "$work/view/fixed-near.png" "$work/indirect/fixed-near.png"
```

The final `cluster` row should show `effective=Indirect` and `indirect_calls=4`. The opaque patch uses GPU culling. The masked patch still draws directly. A successful `cmp` prints nothing. Omit `--require-effective indirect` to inspect the [reason for fallback](docs/gpu-driven-rendering.md#check-eligibility) on a device that does not support this path.

### Try the visibility buffer

This standalone example generates a small two-page PBR model and renders it with one sample per pixel. Run it on a GPU that supports [visibility rendering](docs/visibility-buffer.md#check-whether-a-frame-qualifies) and indexed indirect draws.

```sh
export CARGO_NET_OFFLINE=true
work=$(mktemp -d)
cargo run --locked --offline -p engine-render --example visibility_streaming -- \
  fixture "$work/shared.pack"
cargo run --locked --offline -p engine-render --example visibility_streaming -- \
  "$work/shared.pack" --mode forward --input indirect \
  --require-effective forward --require-input indirect --out "$work/forward"
cargo run --locked --offline -p engine-render --example visibility_streaming -- \
  "$work/shared.pack" --mode visibility --input indirect \
  --require-effective visibility --require-input indirect --out "$work/visibility"
```

Compare `forward/color.png` and `visibility/color.png` in the temporary directory. Both runs use the same geometry, camera and texture detail. The example checks that the requested path ran. Omit the two `--require-*` options to see why an unsupported request fell back. See the [image comparisons](docs/verification.md#visibility-rendering-on-metal-2026-12-20) for measured differences.

Start with forward shading. In the [Metal measurements](docs/performance.md#visibility-shading-on-metal), visibility reduced GPU color time for a heavily overlapping scene with indirect draws, while CPU work and total time per frame increased. Compare both paths with your own content before enabling it.

## Examples

The application examples live in [`examples/`](examples). Run them with `cargo run -p engine-examples --bin <name>`. The renderer crate also includes headless streaming examples. The windowed examples accept `--frames N` (present N frames, print a summary, exit), `--screenshot PATH`, `--size WxH` and `--help`; `offscreen-rendering` and `benchmark` have their own options. The per-example READMEs list the rest.

| Example | Command | Shows |
|---|---|---|
| [`triangle`](examples/triangle) | `cargo run -p engine-examples --bin triangle` | Smallest scene: a vertex-coloured triangle, unlit material. |
| [`textured-cube`](examples/textured-cube) | `cargo run -p engine-examples --bin textured-cube` | Procedural mipmapped texture, lit material, lights, per-frame transform updates. |
| [`mesh-viewer`](examples/mesh-viewer) | `cargo run -p engine-examples --bin mesh-viewer` | Orbit/pan/zoom camera, perspective and orthographic projection, on-demand rendering. `cargo run -p engine-examples --features gltf --bin mesh-viewer -- --model FILE.glb` loads a glTF file. |
| [`custom-shader`](examples/custom-shader) | `cargo run -p engine-examples --bin custom-shader` | Custom WGSL material, custom vertex attributes, application storage buffers, a compute pass and a post-processing pass. |
| [`offscreen-rendering`](examples/offscreen-rendering) | `cargo run -p engine-examples --bin offscreen-rendering` | No window: headless engine, instanced draw, PNG output (`out/offscreen.png`). |
| [`on-demand-rendering`](examples/on-demand-rendering) | `cargo run -p engine-examples --bin on-demand-rendering -- --frames 120 --idle-check` | An idle scene submits no GPU work; one change submits exactly one frame. |
| [`streaming`](crates/engine-render/examples/streaming) | `cargo run --locked --offline -p engine-render --example streaming -- all` | Read two material buffers from a file, memory and a custom source. Check the rendered colors and idle submissions. |
| [`texture-compiler`](examples/texture-compiler) | `cargo run --locked --offline -p engine-examples --features gltf --bin texture-compiler -- --help` | [Compile glTF or individual images](docs/texture-streaming.md) into packs with native mip levels, quality reports and fallbacks. |
| [`cooked_streaming`](crates/engine-render/examples/cooked_streaming) | [Create and play a sample pack](#try-texture-streaming) | Compare mip requests, bytes read, GPU uploads and resident formats as the camera moves. |
| [`geometry_streaming`](crates/engine-render/examples/geometry_streaming) | [Build and play a paged model](#try-geometry-streaming) | Inspect the first complete draw, detail changes, actual page reads and GPU uploads. |
| [`cluster_streaming`](crates/engine-render/examples/cluster_streaming) | [Compare GPU culling with direct drawing](#try-gpu-driven-drawing) | Check the accepted mode, indirect commands and asynchronous requests. |
| [`visibility_streaming`](crates/engine-render/examples/visibility_streaming) | [Try the visibility buffer](#try-the-visibility-buffer) | Generate a PBR scene, compare shading paths and inspect the accepted frame. |
| [`city_hlod`](crates/engine-render/examples/city_hlod) | `cargo run -p engine-render --example city_hlod --locked --offline` | Compile, install and restore a planar city proxy in a generated scene. |
| [`baked_city`](crates/engine-render/examples/baked_city.rs) | [Bake and preview the reference alley](docs/mobile-rendering.md#bake-an-atlas-and-local-lighting) | Write a sidecar, inspect it and render a lighting state. |
| [`benchmark`](examples/benchmark) | `cargo run --release -p engine-examples --bin benchmark` | Headless measurements on the local GPU (see [docs/performance.md](docs/performance.md)). |

## Platform support

| Platform | Backend | Status |
|---|---|---|
| macOS | Metal | Verified by the automated tests (including the GPU tests) and by running every example. Run on Apple silicon; Intel Macs have not been tried. |
| iOS simulator | Metal | Demo app and Swift package tests run on an iPhone 18 Pro simulator (iOS 27.0 and 27.2, arm64); the Swift package tests also ran on an iPhone 17 Pro simulator (iOS 26.5). The x86_64 simulator slice is built but not run. See [docs/verification.md](docs/verification.md). |
| iOS device | Metal | Demo app self-test, background/foreground cycles, lock/unlock and rotation run on an iPhone 18 Pro (iOS 27.2.1); the binaries target iOS 15.0. Physical devices with iOS below 27 and iPad have yet to be tested. See [docs/verification.md](docs/verification.md). |
| Linux | Vulkan | Builds and passes the test suite in CI on Ubuntu, where GPU tests skip themselves if the runner has no adapter. Rendering on Linux has not been checked |
| Windows | DirectX 12 | Not tested |
| Android | Vulkan | Not tested |
| Web | WebGPU | Not tested |

CI also runs `cargo check -p engine-core --target wasm32-unknown-unknown`, which covers only the GPU-free core crate.

## Documentation

| Document | Contents |
|---|---|
| [docs/getting-started.md](docs/getting-started.md) | Prerequisites, building, running examples, a windowed and a headless first program, the `gltf` feature, using the crates as dependencies. |
| [docs/architecture.md](docs/architecture.md) | Crate layering, scene/renderer split, the encode/upload split, bind-group and vertex-buffer contract, frame flow, threading on Apple platforms, C ABI conventions, extension points and their trust tiers, the wgpu upgrade checklist. |
| [docs/rust-api.md](docs/rust-api.md) | Guided tour of the main types with short snippets. |
| [docs/streaming.md](docs/streaming.md) | Local packs, asynchronous workers, memory budgets, Metal submission and retirement. |
| [docs/geometry-streaming.md](docs/geometry-streaming.md) | Compile and inspect geometry pages, supply authored detail levels and verify triangle correspondence. |
| [docs/gpu-driven-rendering.md](docs/gpu-driven-rendering.md) | Choose a culling mode, track individual placements, check fallback and interpret asynchronous feedback. |
| [docs/visibility-buffer.md](docs/visibility-buffer.md) | Choose a shading path, check material and device requirements, inspect frame products and estimate the extra memory. |
| [docs/texture-streaming.md](docs/texture-streaming.md) | Offline asset compiler, per-use texture formats, quality checks, mip selection and device configuration. |
| [docs/custom-rendering.md](docs/custom-rendering.md) | Custom WGSL materials, vertex attributes, storage buffers, raw bind groups, frame hooks (restricted and trusted), post-processing, compute. |
| [docs/resource-lifecycle.md](docs/resource-lifecycle.md) | Handles, CPU copies and GPU realisation, deferred uploads, device loss, trimming, and the Apple surface lifecycle guarantees. |
| [docs/coordinate-systems.md](docs/coordinate-systems.md) | Handedness, axes, depth range, winding, matrices, colour spaces, conversion from other conventions. |
| [docs/energy.md](docs/energy.md) | Compare whole-device Power Profiler captures separately from frame timings. |
| [docs/mobile-rendering.md](docs/mobile-rendering.md) | Architectural rendering controls, resource ownership, pipeline warmup and Apple cadence. |
| [Unreal iOS benchmark](benchmarks/unreal-ios/README.md) | Reproduce the offline workload packs and read the limited device checkpoint results. |
| [docs/performance.md](docs/performance.md) | Performance-relevant design decisions and measured results. |
| [docs/swift-integration.md](docs/swift-integration.md) | C ABI and Swift package integration: building the XCFramework, SwiftUI and UIKit examples, scene API, lifecycle, diagnostics, the demo app, troubleshooting. |
| [docs/verification.md](docs/verification.md) | Dated record of what was run, on which machines, with PASS / NOT RUN status. |
| [docs/roadmap.md](docs/roadmap.md) | Known limitations and candidate next steps. |
| [CHANGELOG.md](CHANGELOG.md), [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) | Project policy files. |

## Testing

```sh
cargo test --workspace
```

This runs, across the workspace:

- unit and documentation tests of `engine-core`, `engine-render`, `engine-ios` and `engine-ffi` (the platform-independent logic of the Apple host uses injected time and runs on every platform), including the compile-fail doctests that show restricted extension code cannot reach the device or the queue;
- GPU integration tests of `engine-render` (`crates/engine-render/tests/gpu_*.rs`), which render headlessly and check pixels, scheduling, resource lifetime, deferred uploads and device-loss recovery;
- `crates/engine-ffi/tests/header_conformance.rs`, which checks the C header against the Rust exports;
- `crates/engine-ios/tests/metal_*.rs` and `crates/engine-ffi/tests/metal_*.rs` on Apple platforms: the whole host on the local GPU with a window-less `CAMetalLayer`. This is not evidence of how iOS behaves when an app resigns or enters the background;
- `examples/tests/example_scenes.rs`, which builds every example scene with the same code the windowed binaries use, renders it headlessly and checks semantic properties (coverage, dominant colours, reactions to state changes).

GPU tests need an adapter. Without one, they print `SKIPPED (no GPU adapter)` and return, so the test run still passes. Set `W3D_REQUIRE_GPU=1` to turn a missing adapter into a failure:

```sh
W3D_REQUIRE_GPU=1 cargo test --locked --offline -p engine-render
W3D_REQUIRE_GPU=1 cargo test --locked --offline -p engine-render --no-default-features --features experimental-metal
W3D_REQUIRE_GPU=1 cargo test --locked --offline --workspace --all-features
```

See the [verification record](docs/verification.md#architectural-rendering-verification-2026-12-20) for Mac and simulator checks. The [signed iPhone checkpoint record](benchmarks/unreal-ios/README.md#device-checkpoint-results) retains the passing IFC comparisons, the passing lit U03/1x recook pose and the later full U03 gate failures.

Only the exact value `1` enables strict GPU testing. Use the strict form to verify that the GPU tests ran on the target machine.

## Licence and contributions

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this project, as defined in the Apache-2.0 licence, is dual licensed as above, without any additional terms or conditions. See [CONTRIBUTING.md](CONTRIBUTING.md). Security reports: [SECURITY.md](SECURITY.md).
