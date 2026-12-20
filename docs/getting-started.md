# Getting started

## Prerequisites

- **Rust.** The workspace pins its toolchain in [`rust-toolchain.toml`](../rust-toolchain.toml) (together with `rustfmt`, `clippy` and the iOS targets), and rustup installs it automatically the first time you run `cargo` in the repository. The workspace manifest declares a minimum supported Rust version (`rust-version`) of 1.100.1, the same as the pinned toolchain, and uses the Rust 2024 edition. CI checks the workspace on that version with `--locked`.
- **A GPU and driver** for a wgpu backend: Metal on macOS and iOS, Vulkan on Linux and Android, DirectX 12 on Windows. Only Metal (macOS and iOS) has been used for rendering (see the [platform table](../README.md#platform-support)).
- **Linux build dependencies.** The examples use winit. If the build fails on a Linux machine, install the usual windowing headers (for example `pkg-config libxkbcommon-dev libwayland-dev libx11-dev`). CI builds the workspace and runs the test suite on Ubuntu, where GPU tests skip themselves without an adapter; rendering on Linux has not been checked.
- For building the Apple host or contributing to Rust on `main`, Xcode and the Rust iOS targets; see [swift-integration.md](swift-integration.md). Swift app consumers adding a release tag by URL do not need Rust installed.

## Building

```sh
git clone https://github.com/ChungTau/rust-wgpu-3d-engine
cd rust-wgpu-3d-engine
cargo build --workspace
cargo test --workspace
```

Release builds (`cargo build --workspace --release`) are what the [performance numbers](performance.md) were measured with.

The XCFramework for the Swift package and C/C++ apps is built with `tools/build/build-xcframework.sh` (see [Building the XCFramework](swift-integration.md#building-the-xcframework)). Its optimised build uses a `dist-*` profile of the root `Cargo.toml` with fat LTO (named by `default_profile` in the script), not the `release` profile the workspace's own builds use, so it takes longer. Its archives are not stripped by default: with Xcode 27.2, stripped archives failed to link into C, C++ and Swift apps (duplicate symbols). `--strip` opts in and must still pass the link matrix that ends every build, `tools/build/link-matrix.sh`, which links a minimal C, C++ and Swift client against every architecture of every slice with default flags and checks the slice's header and exports. `--skip-link-check` skips the matrix for quick local iterations (not with `--strip` or `--zip`).

## Running the examples

```sh
cargo run -p engine-examples --bin triangle
cargo run -p engine-examples --bin textured-cube
cargo run -p engine-examples --bin mesh-viewer
cargo run -p engine-examples --bin custom-shader
cargo run -p engine-examples --bin offscreen-rendering
cargo run -p engine-examples --bin on-demand-rendering
cargo run --release -p engine-examples --bin benchmark
```

Useful flags of the windowed examples:

| Flag | Effect |
|---|---|
| `--frames N` | Present N frames, print a summary, exit. |
| `--screenshot PATH` | Render one frame and write a PNG. |
| `--size WxH` | Window or image size in pixels. |
| `--help` | List the flags of the example. |

`Esc` closes a window. Mouse-driven examples orbit with left-drag, pan with right-drag (or shift + left-drag) and zoom with the scroll wheel. See the README of each example in [`examples/`](../examples) for its own keys.

## First program: windowed

Add the dependencies (see [Using the crates](#using-the-crates-as-dependencies)) and winit 0.30. The program below draws the vertex-coloured triangle of the `triangle` example. `Engine` owns the GPU context, the renderer, the scene and the frame scheduler; `render_frame` draws only when the scheduler allows it, and `needs_frame` tells the event loop whether to ask for a redraw.

```rust
use std::sync::Arc;
use std::time::Instant;

use engine_render::prelude::*;
use winit::application::ApplicationHandler;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::window::{Window, WindowId};

struct App {
    start: Instant,
    window: Option<Arc<Window>>,
    engine: Option<Engine>,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.engine.is_some() {
            return;
        }
        let window = Arc::new(
            event_loop
                .create_window(Window::default_attributes())
                .expect("window"),
        );
        let size = window.inner_size();
        let mut engine = Engine::with_surface(
            Arc::clone(&window),
            (size.width, size.height),
            &GpuConfig::default(),
            EngineConfig::default(),
        )
        .expect("engine");

        let scene = engine.scene_mut();
        let mesh = scene.add_mesh(primitives::triangle()).expect("mesh");
        let material = scene
            .add_material(Material::unlit(Color::WHITE).double_sided())
            .expect("material");
        scene.add_node(Node::new(mesh, material));
        scene.set_camera(
            Camera::perspective(45f32.to_radians(), 0.1, 10.0)
                .looking_at(Vec3::new(0.0, 0.0, 1.6), Vec3::ZERO, Vec3::Y),
        );

        self.window = Some(window);
        self.engine = Some(engine);
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
        let Some(engine) = self.engine.as_mut() else {
            return;
        };
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                let _ = engine.resize(size.width, size.height);
            }
            WindowEvent::RedrawRequested => {
                if let Err(error) = engine.render_frame(self.start.elapsed()) {
                    eprintln!("render error: {error}");
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _: &ActiveEventLoop) {
        if let (Some(engine), Some(window)) = (&self.engine, &self.window) {
            if engine.needs_frame() {
                window.request_redraw();
            }
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let event_loop = EventLoop::new()?;
    event_loop.set_control_flow(ControlFlow::Wait);
    event_loop.run_app(&mut App {
        start: Instant::now(),
        window: None,
        engine: None,
    })?;
    Ok(())
}
```

The engine defaults to on-demand rendering: after the first frame, an unchanged scene submits nothing, and `about_to_wait` stops requesting redraws. For animation, switch to continuous mode with `engine.set_render_mode(RenderMode::Continuous)` and update the scene each frame. Errors such as `RenderError::DeviceLost` and `RenderError::SurfaceLost` need handling in a real application; see [resource-lifecycle.md](resource-lifecycle.md#device-loss).

The `examples/common` crate contains a complete runner (resize handling, input, occlusion, scripted runs) that the examples share.

## First program: headless

No window and no surface are needed. This is the program from the README; it renders into an internal offscreen target and reads the pixels back.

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

`render_to_image` returns an `ImageData` (`Rgba8UnormSrgb` with the default configuration). It renders at the engine's scene time (`engine.set_time(seconds)`, 0 by default) and keeps its offscreen target for later calls of the same size, so a loop of renders does not allocate a target per call. To save it as a PNG, encode `image.pixels` with an image crate; the `offscreen-rendering` example does this with the `png` crate (`examples/common/png_io.rs`). It writes to `out/offscreen.png`.

Without a GPU adapter, `Engine::new_headless` returns `RenderError::Gpu(GpuError::NoAdapter(_))` instead of panicking.

## Enabling glTF loading

`engine-core` has an optional `gltf` feature that provides `GltfLoader`, a `ModelLoader` for binary `.glb` files and `.gltf` files with embedded (`data:`) buffers and images. It imports static geometry with positions, normals, tangents, texture coordinates 0, vertex colours and indices. It flattens node transforms from the default scene or, if none is selected, the first scene. Materials include base colour and metallic-roughness factors and textures, normal and occlusion textures with their scale and strength, the emissive factor, `doubleSided` and alpha mode. The loader ignores skins, animations, morph targets, cameras and lights. It reads from a byte slice and rejects external resource references.

```toml
engine-core = { git = "https://github.com/ChungTau/rust-wgpu-3d-engine", features = ["gltf"] }
```

The loader shares decoded geometry across all nodes that reference the same glTF mesh primitive. Register each shared mesh once and reuse its `MeshHandle` on every corresponding scene node to share the GPU mesh. This example follows the same approach as `mesh-viewer`.

```rust
use std::collections::{hash_map::Entry, HashMap};
use std::sync::Arc;

use engine_core::{GltfLoader, ModelLoader};
use engine_render::prelude::*;

fn load(scene: &mut Scene, bytes: &[u8]) -> Result<(), Box<dyn std::error::Error>> {
    let model = GltfLoader::new().load(bytes)?;
    let mut textures = Vec::new();
    for image in model.images {
        textures.push(scene.add_texture(image, TextureOptions::default())?);
    }
    let mut meshes = HashMap::new();
    for primitive in model.primitives {
        let mesh = match meshes.entry(Arc::as_ptr(&primitive.mesh)) {
            Entry::Occupied(entry) => *entry.get(),
            Entry::Vacant(entry) => *entry.insert(scene.add_shared_mesh(primitive.mesh)?),
        };
        let desc = primitive
            .material
            .and_then(|i| model.materials.get(i))
            .cloned()
            .unwrap_or_default();
        let texture = |index: Option<usize>| index.and_then(|i| textures.get(i).copied());
        let material = scene.add_material(Material::from_desc_with_textures(
            &desc,
            [
                texture(desc.base_color_texture),
                texture(desc.metallic_roughness_texture),
                texture(desc.normal_texture),
                texture(desc.occlusion_texture),
            ],
        ))?;
        scene.add_node(Node::new(mesh, material).with_transform(primitive.transform));
    }
    Ok(())
}
```

To run the viewer on a file: `cargo run -p engine-examples --features gltf --bin mesh-viewer -- --model path/to/model.glb`. glTF uses the same conventions as the engine (right-handed, +Y up, UV origin top-left), so no conversion is needed.

## Using the crates as dependencies

The crates are not on crates.io. Depend on them through git (or a local path):

```toml
[dependencies]
engine-core = { git = "https://github.com/ChungTau/rust-wgpu-3d-engine" }
engine-render = { git = "https://github.com/ChungTau/rust-wgpu-3d-engine" }
```

`engine-render` re-exports `engine_core` and `wgpu` (as `engine_render::wgpu`), so the pair above is only needed if you want `engine-core` features such as `gltf`. `engine_render::prelude::*` brings in the common types of both crates, including `Vec3`, `Mat4`, `Color`, `Camera` and `primitives`.

`engine-core` depends only on glam and bytemuck and has no GPU code, so it can be used on its own, for example for camera math or mesh processing.

To run in the iOS simulator, also patch `wgpu-hal` the way this repository does. Cargo applies `[patch]` only in the root workspace, so the repository's own entry does not reach your project, and `wgpu-hal` 31.0.1 from crates.io aborts the simulator when the Metal device is created ([vendor/README.md](../vendor/README.md)):

```toml
[patch.crates-io]
wgpu-hal = { git = "https://github.com/ChungTau/rust-wgpu-3d-engine" }
```

Remove the entry once a `wgpu-hal` 31.x release on crates.io contains the fix. macOS and iOS devices do not need it.

## Experimental features

Some APIs reach past what wgpu and WGSL can check: Metal Shading Language passed to Metal unchecked, and Metal encoded directly into a frame. They are behind the `experimental-metal` feature, off by default in the Rust crates:

```toml
[dependencies]
engine-render = { git = "https://github.com/ChungTau/rust-wgpu-3d-engine", features = ["experimental-metal"] }
# or, for the Apple host (enables engine-render's feature too):
engine-ios = { git = "https://github.com/ChungTau/rust-wgpu-3d-engine", features = ["experimental-metal"] }
```

| Behind `experimental-metal` | Crate |
|---|---|
| `ValidatedShader::with_msl_fragment`, `Scene::add_shader_with_msl_fragment` ([MSL fragment stages and programmable blending](custom-rendering.md#experimental-msl-fragment-stages-and-programmable-blending)) | `engine-render` |
| Order-independent transparency: `RenderSettings::order_independent_transparency` exists without the feature but is ignored | `engine-render` |
| `SceneClient::create_shader_with_msl_fragment`; `NativeMetal`, `NativeMetalHooks`, `NativePass`, `NativeDevice`, `NativeFrameInfo`, `NativeMetalCaps` ([native Metal passes](custom-rendering.md#experimental-native-metal-passes), [tile shaders and imageblocks](custom-rendering.md#tile-shaders-and-imageblocks)) | `engine-ios` |

What the feature does not change:

- **Semver.** Experimental APIs are outside the semver guarantees: they may change or go away in any release, including a patch release.
- **Everything else stays.** Features only add: the types those APIs use (`BlendMode::Programmable`, `GpuConfig::passthrough_shaders`, `GpuCapabilities::msl_fragment_shaders`, `RenderError::Hook`) and frame stages (`FrameHooks::stages`, `encode_stage`, `Renderer::encode_frame`, `SceneClient::set_frame_hooks`) exist with or without it, so turning it on in one dependency never breaks another. Per-node immediate data is not experimental and needs no feature; it is enabled at run time with `GpuConfig::immediate_size`.
- **The C ABI and Swift.** `engine-ffi` turns the feature on by default, so the XCFramework, the header and the Swift package always have the experimental functions. What a build can run is reported by `w3d_library_capabilities()` (below).
- **Run-time capabilities.** The feature makes the APIs available; whether they work depends on the device (Metal, passthrough shaders, an Apple GPU family for tile shaders). The iOS host asks for passthrough shaders whenever Metal offers them, in builds with the feature.

### Capabilities of a build

`w3d_library_capabilities()` (Swift `EngineHost.capabilities`, a `LibraryCapabilities` set) returns the `W3DCapability` bits the linked library has compiled in. It is a fact of the build (its features and target), constant for the process, readable from any thread, and independent of the ABI revision. Every function and constant of the header exists in every build; without a bit, the matching entry point answers as follows ("build" means the bit is missing; "device" means the build has it but the GPU cannot run it):

| Entry point (capability) | Bit present when | Build lacks it | Device lacks it | How to tell what ran |
|---|---|---|---|---|
| `w3d_engine_set_native_hooks`, Swift `setNativeHooks(_:)` (`W3D_CAPABILITY_NATIVE_METAL`, `.nativeMetal`) | `experimental-metal` on, Apple platform (the simulator included) | `W3D_STATUS_UNSUPPORTED` / `.unsupported`; nothing installed | installed; the stages run, and the device info says what the GPU offers | the call's status; `W3DNativeDeviceInfo` / `NativeDeviceInfo` |
| `w3d_native_pass_*_encoder` (`W3D_CAPABILITY_NATIVE_METAL`) | as above | null | null if Metal refuses one | the returned encoder |
| `w3d_shader_create_with_msl_fragment`, Swift `makeShader(wgsl:mslFragment:name:)` (`W3D_CAPABILITY_MSL_FRAGMENT`, `.mslFragment`) | as above, but not in the iOS simulator | `W3D_STATUS_UNSUPPORTED` / `.unsupported`, after the arguments are checked and before the WGSL is validated; nothing registered | registered; the failure is queued for `w3d_engine_poll_error` / `drainErrors()` and its materials are not drawn | the call's status; `w3d_engine_poll_error` / `drainErrors()` |
| `W3D_RENDER_FEATURE_ORDER_INDEPENDENT_TRANSPARENCY`, Swift `.orderIndependentTransparency` (`W3D_CAPABILITY_ORDER_INDEPENDENT_TRANSPARENCY`) | as MSL fragment stages | accepted and ignored: blended materials are sorted and `transparency_draw_calls` stays 0 | accepted and ignored (a GPU other than an Apple GPU) | `w3d_engine_effective_render_features` / `Engine.effectiveRenderFeatures`: status `UNSUPPORTED_BUILD` (`.unsupportedBuild`) or `UNSUPPORTED_DEVICE` (`.unsupportedDevice`) once a frame with the request was encoded (`pending` 0) |

The default XCFramework (`experimental-metal` on) has all three bits on devices and Macs, and only `W3D_CAPABILITY_NATIVE_METAL` in the iOS simulator. The Rust crates have no such function: there the feature decides at compile time, `GpuCapabilities` (for example `msl_fragment_shaders`) what the device can run, and `Engine::effective_features` (`Renderer::effective_features`, `SceneClient::effective_features`) which optional passes a frame ran and why not ([requested and effective features](rust-api.md#requested-and-effective-features)). The same query covers the non-experimental passes too: the depth prepass, occlusion culling and tiled lighting report `NO_DEPTH_BUFFER` without a depth buffer and `UNSUPPORTED_DEVICE` on a device that cannot run them.

The experimental APIs are also the trusted tier of the engine's extensions: native Metal stages get the Metal device (which can make a command queue of its own) and MSL fragment stages are unchecked input, so the Apple host's guarantees do not cover what they do. Frame hooks and painters written in safe Rust, and applications that only use the scene API, are restricted ([extension tiers](architecture.md#extension-tiers)).

## Next steps

- [rust-api.md](rust-api.md): the main types, with snippets.
- [custom-rendering.md](custom-rendering.md): your own shaders, passes and compute.
- [architecture.md](architecture.md): how the pieces fit together.
