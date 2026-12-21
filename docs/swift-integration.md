# Swift and C integration

The engine is usable from Swift through the `WGPU3DEngine` Swift package, which wraps the C ABI in [`include/w3d_engine.h`](../include/w3d_engine.h). Non-Swift hosts can call the C ABI directly (see [The C ABI](#the-c-abi)). What has been run and on what is recorded in [verification.md](verification.md); this page says what to do, not what was proven.

Contents: [Requirements](#requirements), [Building the XCFramework](#building-the-xcframework), [Adding the package](#adding-the-package-to-an-app), [SwiftUI](#minimal-swiftui-app), [UIKit](#minimal-uikit-view-controller), [Scene API tour](#scene-api-tour), [Threading](#threading), [Lifecycle](#lifecycle), [Diagnostics](#diagnostics), [The C ABI](#the-c-abi), [The demo app](#the-demo-app), [Troubleshooting](#troubleshooting).

## Requirements

| | |
|---|---|
| Xcode, Swift | Built and tested with Xcode 27.2 and Swift 6.4.2. The package manifest declares `swift-tools-version: 5.9`; toolchains other than the one above have not been tried. |
| Rust | The toolchain pinned in [`rust-toolchain.toml`](../rust-toolchain.toml) (installed by rustup on first use). It lists the three iOS targets `aarch64-apple-ios`, `aarch64-apple-ios-sim` and `x86_64-apple-ios`. The macOS slice also needs `aarch64-apple-darwin`, which is the host target on an Apple silicon Mac. |
| Deployment targets | iOS 15.0 and macOS 12.0 (declared in `Package.swift`, and the default of the build script). Verified by building: the device binary reports `minos 15.0`. The lowest OS version on which anything was actually run is iOS 27; running on iOS 15 to 26 is untested. |
| Hardware | An Apple silicon Mac to build. The macOS slice is arm64 only. |

The Swift sources compile without warnings under strict concurrency checking (`complete`) and in Swift 6 language mode.

## Building the XCFramework

The package links the C ABI and the Rust code through a binary target, `WGPU3DEngineFFI`:

- **Release tags (`vX.Y.Z`, consumers):** tagged commits point `WGPU3DEngineFFI` at the checksummed `WGPU3DEngineFFI.xcframework.zip` attached to the GitHub release. No Rust toolchain is needed.
- **`main` (contributors):** `Package.swift` on `main` uses the local path `build/WGPU3DEngineFFI.xcframework` (never committed), so changes to the Rust crates take effect as soon as you rebuild. Clone the repository and build it before running `swift build`, `swift test`, or opening an app that depends on the local checkout:

```sh
git clone https://github.com/ChungTau/rust-wgpu-3d-engine
cd rust-wgpu-3d-engine
tools/build/build-xcframework.sh
```

Options (`tools/build/build-xcframework.sh --help` prints them):

| Option | Effect |
|---|---|
| `--release` | Optimised build with the shipping profile (default): `dist-naga-z` of the root `Cargo.toml`, fat LTO and one codegen unit, naga optimised for size. It is set in one place, `default_profile` near the top of `tools/build/build-xcframework.sh`; `--help` prints it. |
| `--profile NAME` | Optimised build with another Cargo profile: one of the `dist-*` profiles (they differ in opt-level; `--help` lists them), or `release` (no LTO, the archive of earlier versions; for comparisons, such as per-crate size attribution from a link map). |
| `--debug` | Debug build (the `dev` profile). |
| `--ios-only` | Skip the macOS slice. Without the macOS slice, `swift build` and `swift test` cannot run on the Mac. |
| `--deployment-target X.Y` | Minimum iOS version of the Rust code (default 15.0, or `IPHONEOS_DEPLOYMENT_TARGET`). |
| `--strip` | Strip debug symbols from the archives of an optimised build (`strip -S`). Opt-in: with Xcode 27.2 a stripped archive of the non-LTO `release` profile did not link into apps (duplicate symbols); stripped LTO archives have passed. The link matrix still decides; it cannot be skipped with `--strip`. |
| `--no-strip` | Keep debug symbols (the default; kept for compatibility). |
| `--skip-link-check` | Do not run `tools/build/link-matrix.sh` on the result. For quick local iterations only; not with `--strip` or `--zip`. |
| `--check-lto ARCHIVE` | Only run the LTO check of a `dist-*` archive on `ARCHIVE`, and build nothing. |
| `--zip` | Also write `build/WGPU3DEngineFFI.xcframework.zip` and print its SwiftPM checksum. |

Environment: `CARGO_TARGET_DIR` (default `<repo>/target`) and `MACOSX_DEPLOYMENT_TARGET` (default 12.0).

The script checks that the tools and Rust targets exist and tells you what to install if not. It ends with `tools/build/link-matrix.sh`, which checks the final XCFramework the way an app consumes it: for every architecture of every slice, the slice's `w3d_engine.h` and module map must be identical to the repository's, the archive must export exactly the functions the header declares, and a minimal C, C++ and Swift client (`tools/build/fixtures/`) must link against it with default flags, without duplicate-symbol or deployment-target warnings. `tools/release/prepare-release.sh` runs it again on the unzipped release archive and `tools/release/verify-release.sh` on the downloaded asset. A successful build writes `build/WGPU3DEngineFFI.stamp` beside the XCFramework with the source fingerprint, profile and commit. The stamp also records whether the build is iOS-only. `tools/build/check-xcframework.sh` checks the stamp against the current sources, verifies the expected slice inventory and confirms the four crate markers in each architecture. The Swift tests fail for a stale local build. See [Troubleshooting](#troubleshooting) and [XCFramework freshness checks](verification.md#xcframework-freshness-checks).

The build produces these slices.

| Slice | Contents | Size (`--release`, not stripped) |
|---|---|---:|
| `ios-arm64` | iOS devices | 12.8 MiB |
| `ios-arm64_x86_64-simulator` | iOS simulator, arm64 and x86_64 | 24.8 MiB |
| `macos-arm64` | macOS on Apple silicon, for `swift build` / `swift test` rather than for shipping Mac apps | 12.7 MiB |

Optimised builds compile the static library alone (`cargo rustc --crate-type staticlib`) with fat LTO and one codegen unit, and fail if LTO did not take effect (with `engine-ffi`'s second crate type, `rlib`, Cargo would silently drop it). Without LTO (`--profile release`, as the archives of 0.1.x, which were 37.0, 72.5 and 37.3 MiB) the slices are about three times larger. The archives are not stripped by default; apps should link with dead-code stripping (`DEAD_CODE_STRIPPING = YES`, Xcode's default for Release) and strip their executable (the default for App Store archives). An arm64 iOS app that links every C function then carries about 4.07 MB of the engine (5.85 MB without LTO; 5.75 MB with 0.1.1), a minimal client about 2.95 MB. A four-slice LTO build takes about 1.5 to 2.5 minutes on an M5 Pro, up to twice the non-LTO build. These sizes were measured with Xcode 27.2 and `dist-naga-z`; they are not a guarantee for other toolchains or profiles. See [performance.md](performance.md#performance-work-december-2026) for the other profiles.

The `x86_64` simulator slice is built; it has not been run (see [verification.md](verification.md)). Each XCFramework also carries `LICENSES/` (`LICENSE-MIT`, `LICENSE-APACHE` and `THIRD-PARTY-LICENSES.txt`).

## Adding the package to an app

**Using a release tag by URL (recommended for apps):**

In Xcode: *File > Add Package Dependencies...*, enter `https://github.com/ChungTau/rust-wgpu-3d-engine`, and choose a version rule (while pre-1.0, prefer *Up to Next Minor Version* from `0.1.1`). In a `Package.swift`:

```swift
dependencies: [
    .package(url: "https://github.com/ChungTau/rust-wgpu-3d-engine", .upToNextMinor(from: "0.1.1")),
],
targets: [
    .target(name: "MyApp", dependencies: [
        .product(name: "WGPU3DEngine", package: "rust-wgpu-3d-engine"),
    ]),
]
```

> [!NOTE]
> Always depend on a version tag, never `branch: "main"`. On `main`, `Package.swift` references a local `build/WGPU3DEngineFFI.xcframework` path that only exists after running `tools/build/build-xcframework.sh`. Because the package is pre-1.0, minor versions may contain breaking changes, so prefer `.upToNextMinor(from:)` over `from:`. The `macos-arm64` slice is Apple silicon only (for `swift build` / `swift test`, not shipping macOS apps).

**Using a local checkout (contributors working on Rust):**

Run `tools/build/build-xcframework.sh` first, then in Xcode use *File > Add Package Dependencies > Add Local...* and choose the repository folder, or in `Package.swift`:

```swift
dependencies: [
    .package(path: "../rust-wgpu-3d-engine"),
],
targets: [
    .target(name: "MyApp", dependencies: [
        .product(name: "WGPU3DEngine", package: "rust-wgpu-3d-engine"),
    ]),
]
```

With [xcodegen](https://github.com/yonaskolb/XcodeGen), as the [demo](../examples/ios-demo/project.yml) does:

```yaml
packages:
  WGPU3DEngine:
    path: ../..
targets:
  MyApp:
    type: application
    platform: iOS
    dependencies:
      - package: WGPU3DEngine
        product: WGPU3DEngine
```

Before running `prepare-release.sh`, run `python3 tools/build/sync-shaders.py --check` from the repository root. The shared interface in `shaders/shared/interface.wgsl` is part of the XCFramework source fingerprint.

**Cutting a release (maintainers):** `tools/release/prepare-release.sh <VERSION>` builds the reproducible zip, computes its SHA-256 checksum, and rewrites the `BEGIN/END binary-target` block in `Package.swift` for a detached tag-only commit. Never move or re-push a published tag (fix mistakes with a new patch release), push the tag and create the GitHub release back-to-back so the asset URL does not 404, and upload the exact zip whose checksum is in the manifest. After publishing, verify with `tools/release/verify-release.sh <VERSION>`.

The package links `Metal`, `CoreGraphics`, `Foundation` and `QuartzCore` itself. To let ProMotion iPhones present above 60 Hz, add `CADisableMinimumFrameDurationOnPhone` (true) to the app's Info.plist and ask for it with `preferredFrameRateRange`.

On macOS the package builds and its tests run, but `EngineView` and `EngineUIView` are UIKit-only, and no AppKit view wrapper is provided. `Engine`, `EngineHost` and `Engine.tick(layer:view:)` are available there.

## Minimal SwiftUI app

```swift
import SwiftUI
import simd
import WGPU3DEngine

@MainActor
final class SceneModel: ObservableObject {
    let engine: Engine?
    let cube: Node?
    @Published var error: String?

    init() {
        do {
            let engine = try Engine()
            try engine.setClearColor([0.05, 0.05, 0.07, 1])
            try engine.setDirectionalLight(direction: [-0.4, -1, -0.3], intensity: 2)
            try engine.setAmbientLight(color: [0.4, 0.45, 0.5], intensity: 0.4)
            try engine.setPerspective(fovY: 50 * .pi / 180, near: 0.1, far: 100)
            try engine.setOrbit(target: [0, 0, 0], distance: 4, yaw: 0.6, pitch: 0.4)
            let mesh = try engine.makeMesh(.box(width: 1, height: 1, depth: 1))
            let material = try engine.makeMaterial(.lit(color: [0.8, 0.3, 0.2, 1]))
            cube = try engine.makeNode(mesh: mesh, material: material)
            self.engine = engine
        } catch {
            self.engine = nil
            self.cube = nil
            self.error = "\(error)"
        }
    }

    func spin(_ time: Double) {
        guard let engine, let cube else { return }
        let c = Float(cos(time)), s = Float(sin(time))
        let rotationY = simd_float4x4(columns: ([c, 0, -s, 0], [0, 1, 0, 0],
                                                [s, 0, c, 0], [0, 0, 0, 1]))
        try? engine.setTransform(rotationY, of: cube)
    }
}

@main
struct CubeApp: App {
    @StateObject private var model = SceneModel()

    var body: some Scene {
        WindowGroup {
            if let engine = model.engine {
                EngineView(engine: engine)
                    .cameraControls(true)
                    .onFrame { [model] frame in model.spin(frame.timestamp) }
                    .ignoresSafeArea()
            } else {
                Text(model.error ?? "No engine")
            }
        }
    }
}
```

This is a sketch assembled from the package API and the structure of the demo ([`ContentView.swift`](../examples/ios-demo/Sources/ContentView.swift), [`DemoModel.swift`](../examples/ios-demo/Sources/DemoModel.swift), [`DemoScene.swift`](../examples/ios-demo/Sources/DemoScene.swift)); the demo itself is what has been built and run. Keep the `Engine` alive for as long as the view is shown.

## Minimal UIKit view controller

```swift
import UIKit
import WGPU3DEngine

final class CubeViewController: UIViewController {
    private var engine: Engine?
    private var engineView: EngineUIView?

    override func viewDidLoad() {
        super.viewDidLoad()
        do {
            let engine = try Engine()
            try engine.setPerspective(fovY: 50 * .pi / 180, near: 0.1, far: 100)
            try engine.setOrbit(target: [0, 0, 0], distance: 4, yaw: 0.6, pitch: 0.4)
            let mesh = try engine.makeMesh(.box(width: 1, height: 1, depth: 1))
            let material = try engine.makeMaterial(.lit(color: [0.8, 0.3, 0.2, 1]))
            _ = try engine.makeNode(mesh: mesh, material: material)

            let view = EngineUIView(engine: engine)
            view.frame = self.view.bounds
            view.autoresizingMask = [.flexibleWidth, .flexibleHeight]
            view.onStateChange = { state in print(state.surfaceState, state.refusal) }
            self.view.addSubview(view)
            self.engine = engine
            self.engineView = view
        } catch {
            print("engine setup failed: \(error)")
        }
    }
}
```

`EngineUIView` ticks the engine from a display link, opens a surface on its layer once the app is active, the view is in a window and sized, and detaches the surface when the view leaves its window. Call `tearDown()` before discarding a view that is still in a window.

## Compact static Unlit meshes

Use `Engine.makeStaticUnlitMesh(standardVertexData:indices:)` for immutable triangle lists that use built-in Unlit materials. Pass tightly packed native-endian 48-byte standard vertices with finite floats and, optionally, a nonempty `[UInt32]` index list. A non-indexed mesh is valid when its vertices form complete triangles.

```swift
import Foundation
import WGPU3DEngine

@MainActor
func addStaticProp(to engine: Engine, vertices: Data, indices: [UInt32]?) throws -> Node {
    let packed = try engine.makeStaticUnlitMesh(standardVertexData: vertices, indices: indices)
    let material = try engine.makeMaterial(.unlit(color: [0.8, 0.3, 0.2, 1]))
    print("Packed vertex stride is \(packed.vertexStride) bytes")
    return try engine.makeNode(mesh: packed.mesh, material: material)
}
```

The engine preserves positions and index order and drops normals. It keeps all UVs if any vertex has a UV other than positive zero, and all colours if any vertex has a colour other than unit RGBA. The resulting stride is 12 bytes for position, 20 with UV, 28 with colour, or 36 with both. The caller can release the input bytes on return. Keep the original asset for other shaders or dynamic updates. Device recovery uses the retained packed geometry under the usual scene copy policy.

Mesh creation and subsequent scene edits can throw. Nodes based on a packed mesh require built-in Unlit on creation and material changes. A packed mesh can be used as an LOD only on a node based on a packed mesh. Custom vertex consumers must use the resulting layout. When opaque surfaces overlap at exactly the same depth, switching layouts can change sort order and which surface wins. Avoid exact depth ties when a particular winner is required.

The additive C entry point `w3d_mesh_create_static_unlit` returns the mesh and packed stride on success and leaves both outputs untouched on failure. It applies admission checks to the original input sizes before reading or packing them. See [the C header](../include/w3d_engine.h) for pointer and size requirements.

## Scene API tour

All scene calls are methods of `Engine`. They validate their arguments before returning and throw `EngineError` on failure. The render thread applies queued changes in order. In on-demand mode a scene edit requests a frame for that engine's view. An edit that leaves the scene unchanged requests no frame, and editing one engine leaves other engines' idle views alone. A call that carries data (meshes, vertices, textures, storage buffers and writes to them, shaders, instances, immediate data) throws `.refused` when the changes waiting for the render thread would pass 512 MiB with it; nothing changed, so try again later, once the render thread has applied what waits (it starts with the first view shown, so a scene larger than that cannot be loaded before).

**Raw bytes.** Every byte handed to the engine must be initialized, padding included: the library reads all of them. Build vertices, storage buffer elements and immediate blocks with `PackedBytes`, which starts zero-filled and writes fields at explicit byte offsets (`write(_:element:offset:)` for integers, `Float`, SIMD vectors and `simd_float4x4`; a `SIMD3<Float>` takes 12 bytes, never the 16 of its in-memory form), and pass it to the `packed:` overloads of `makeMesh`, `updateVertices`, `makeStorageBuffer`, `updateStorageBuffer` and `setImmediates`. A write outside an element traps:

```swift
// position (float32x3) at 0, weight (float32) at 12: stride 16.
var vertices = PackedBytes(count: positions.count, stride: 16)
for (i, position) in positions.enumerated() {
    vertices.write(position, element: i, offset: 0)   // SIMD3<Float>: 12 bytes
    vertices.write(weights[i], element: i, offset: 12)
}
let mesh = try engine.makeMesh(packed: vertices, attributes: [
    VertexAttribute(.position, format: .float32x3, offset: 0, shaderLocation: 0),
    VertexAttribute(.custom(id: 1), format: .float32, offset: 12, shaderLocation: 5),
])
```

The overloads generic over a trivial Swift type (arrays of structs, `SIMD4<Float>` values) are an expert API: they zero each element's tail padding, but the type must have no internal padding (no gaps between fields and no `SIMD3` field, whose fourth lane is padding) and its layout must match the shader's.

**Upload budget.** Pass a byte target in `EngineConfiguration(uploadBudget:)` when creating an engine to spread a large load over several frames. The default, `nil`, and any nonpositive value disable the budget. A positive value rounds up to a multiple of 16 MiB, capped at 4,080 MiB. The frame includes the command that reaches the target. The painter resumes applying queued changes as frames become available. See [Upload budget](resource-lifecycle.md#upload-budget).

**Meshes.** `makeMesh(_ primitive:)` creates a procedural mesh: `.triangle`, `.quad`, `.plane`, `.box`, `.sphere`, `.cylinder`, `.torus`. `makeMesh(vertices: [StandardVertex], indices:usage:)` takes the standard layout (location 0 position, 1 normal, 2 uv, 3 colour). Custom vertex layouts go through `makeMesh(vertices:attributes:indices:topology:usage:)`, which accepts an array of trivial structs (or raw bytes or `Data`) and a `[VertexAttribute]`. A `.float32x3` position at location 0 is required; locations 0...10 are available and 11...15 belong to instance data:

```swift
struct FieldVertex { var x, y, z, weight: Float }

let mesh = try engine.makeMesh(
    vertices: vertices,
    attributes: [
        VertexAttribute(.position, format: .float32x3, offset: 0, shaderLocation: 0),
        VertexAttribute(.custom(id: 1), format: .float32,
                        offset: MemoryLayout<FieldVertex>.offset(of: \.weight) ?? 12,
                        shaderLocation: 5),
    ],
    indices: .uint32(indices), usage: .dynamic)
```

Use `usage: .dynamic` for meshes that will be rewritten with `updateVertices(of:startingAt:with:)`.

**Textures.** `makeTexture(rgba8:width:height:options:)` takes RGBA8 pixels (rows top to bottom, no padding) as `Data` or a raw buffer. `makeTexture(cgImage:options:)` redraws a `CGImage` and uses Accelerate to convert it to straight-alpha RGBA8 in sRGB. This CPU conversion happens before the queue admission check. A side may be 1 to 16384 pixels; a larger image throws `.invalidData` before it is converted or copied. `TextureOptions` sets `srgb`, `mipmaps`, `filter` and `addressMode`. Mip chains are generated on the CPU at creation.

**Materials.** `makeMaterial(_ descriptor: MaterialDescriptor)`. The built-in kinds are `.unlit(color:texture:)` and `.lit(color:texture:)` (Lambert: one directional light, ambient light and the local point and spot lights). A descriptor also carries up to four textures and four storage buffers, `blend` (`.opaque`, `.alpha`, `.premultiplied`, `.additive`, and the experimental `.programmable`), `cull`, `depthTest` and `depthWrite`. `setColor(_:of:)` changes a built-in material's colour afterwards.

**Custom WGSL and storage buffers.** `makeShader(wgsl:name:)` validates the source before returning and throws `EngineError` with code `.shaderError` and the diagnostic otherwise. The engine prepends nothing: start the source with `ShaderSource.prelude`, the prelude custom shaders are compiled with (frame globals, instance inputs, helpers). A custom material takes a uniform block of at most 256 bytes (a multiple of 16) in `@group(1) @binding(0)` and up to four read-only application storage buffers in bind group 2:

```swift
let buffer = try engine.makeStorageBuffer([SIMD4<Float>(0, 0, 0, 1)])
let shader = try engine.makeShader(wgsl: ShaderSource.prelude + mySource, name: "field")
var descriptor = MaterialDescriptor.custom(
    shader: shader, parameters: SIMD4<Float>(1, 1, 1, 1), buffers: [buffer])
descriptor.cull = .none
let material = try engine.makeMaterial(descriptor)

try engine.updateStorageBuffer(buffer, with: [SIMD4<Float>(time, 0, 0, 1)])  // every frame
try engine.setParameters(SIMD4<Float>(1, 0.5, 0.5, 1), of: material)
```

The demo's [`DemoScene.swift`](../examples/ios-demo/Sources/DemoScene.swift) contains a complete custom shader that reads a storage buffer and a custom vertex attribute. Built-in shaders are `Shader.unlit` and `Shader.standard`.

**Nodes and instancing.** `makeNode(mesh:material:transform:)`, then `setTransform`, `setTint`, `setVisible`, `setMaterial`. `setInstances(_:of:)` draws the node's mesh once per `Instance(transform:tint:)`, relative to the node's transform; an empty array returns the node to a single draw. Transforms are `simd_float4x4` (column-major). Instances with the same mesh and material are batched into one draw call.

**Immediate data.** `setImmediates(_:of:)` gives a node a few bytes (4 to 256, a multiple of 4; a trivial value such as `SIMD4<Float>` or a struct mirroring the WGSL one) that its custom shader reads from a `var<immediate>` block when the node is drawn; `clearImmediates(of:)` removes them. The device only enables it when the host is configured for it, before anything else: `try EngineHost.configure(HostConfiguration(immediateSize: 32))`. See [per-node immediate data](custom-rendering.md#per-node-immediate-data).

**Programmable blending (experimental).** `makeShader(wgsl:mslFragment:name:)` registers a shader whose vertex stage comes from WGSL (validated as above) and whose fragment stage is Metal Shading Language, passed to Metal unchecked; it may read the colour already in the target as `float4 dst [[color(0)]]`. Use its material with `blend: .programmable`. MSL that does not compile is not thrown: it arrives later as a render error (`drainErrors()`) and the material is skipped. The caller guarantees that `fs_main` matches the WGSL vertex outputs and the resource slots, that every access stays in bounds and that the source is trusted. Real devices and Apple-silicon Macs only: in the simulator the call throws `.unsupported` (the library lacks `LibraryCapabilities.mslFragment`), so check `EngineHost.capabilities` first and fall back to a WGSL shader. Slot rules and limits: [MSL fragment stages and programmable blending](custom-rendering.md#experimental-msl-fragment-stages-and-programmable-blending).

**Native Metal passes (experimental).** `setNativeHooks(_:)` installs an object conforming to `NativeMetalHooks` whose `encode(_:pass:)` encodes Metal into stages of every frame (before or after the main pass, or at the end of the frame), with encoders the engine creates on its own command buffer (`NativePass.renderEncoder(descriptor:)`, `computeEncoder()`, `blitEncoder()`). Its methods run on the render thread, so the type must be `Sendable` and guard state shared with the main thread. It must never commit, present, wait or make a command queue; returning false drops the frame and removes the hooks. **Native hooks are the trusted tier** of the engine's extensions: they receive the `MTLDevice`, which can make a command queue of its own, and the library cannot prevent that or check the contract; work they submit themselves is outside the host's lifecycle guarantees ([extension tiers](architecture.md#extension-tiers)). Swift and C have no restricted hook (the Rust API's restricted hooks rely on Rust's `unsafe` boundary): an application that only uses the scene API and installs no native hooks is in the restricted tier, and shaders with an MSL fragment stage are trusted input (no queue, but unchecked source). On GPUs with tile shaders (`NativeDeviceInfo.tileShaders`; never the simulator) the pass may use tile shaders and imageblocks. See [native Metal passes](custom-rendering.md#experimental-native-metal-passes) and [tile shaders and imageblocks](custom-rendering.md#tile-shaders-and-imageblocks).

**Optional passes.** `EngineConfiguration(renderFeatures:)` and `setRenderFeatures(_:)` turn on the renderer's optional passes, a `RenderFeatures` set (none by default): `.depthPrepass`, `.occlusionCulling` (GPU occlusion culling; it runs the prepass), `.tiledLighting` (raises the local light limit to 256) and the experimental `.orderIndependentTransparency` (built-in materials with `.alpha` or `.premultiplied` blending, combined in tile memory instead of sorted; Apple GPUs only, ignored by the simulator). A change applies from the next frame and keeps the scene; `engine.renderFeatures` is the set in use. `setAmbientOcclusion(_:)` takes an `AmbientOcclusion(radius:intensity:bias:)` or `nil`. `setLevelsOfDetail(_:cullDistance:hysteresis:of:)` gives a node coarser meshes (`LevelOfDetail(mesh:distance:)`, by increasing camera distance), a distance beyond which it is hidden and the hysteresis fraction (0 to 0.5, `LevelOfDetail.defaultHysteresis` 0.05: how much closer than a boundary the node must come to return to a finer level); `clearLevelsOfDetail(of:)` removes them. `setLODBias(_:)` divides every node's camera distance before its level is chosen (1 by default; 0.5 switches to coarser meshes at half the distance). `engine.renderStats` (`RenderStats`) counts what the most recent frame did: `prepassDrawCalls`, `ambientOcclusionPasses`, `nodesLODReduced`, `nodesLODCulled`, `occlusionCulledDraws`, `occlusionTestedInstances`, `localLights` (the local lights shaded with, see below), `lightTiles` and `transparencyDrawCalls`. A feature the device cannot run is ignored and its counter stays 0. When each pays, and what it costs: [the Rust API tour](rust-api.md#depth-prepass) and [performance.md](performance.md).

**Which features ran.** `engine.effectiveRenderFeatures` (`EffectiveRenderFeatures`) says which render features the most recent frame ran and, for each requested one it did not, why: `status(of:)` gives a `RenderFeatureStatus` per `RenderFeatures` bit (`.on`, `.implied` for the depth prepass that occlusion culling or ambient occlusion run, `.off`, or a reason: `.unsupportedBuild`, `.unsupportedDevice`, `.noDepthBuffer`, `.overridden`, `.missingPrerequisite`, or `.unknown(code)` for a reason a later library adds, which reads as requested and not in effect; `isEffective` is true for `.on` and `.implied`, `isRefused` for every reason), `ambientOcclusion`, `bloom` and `toneMapping` the scene-wide ones (bloom and tone mapping cannot be set through Swift or C yet and read `.off`), `requested`, `resolved` and `effective` the sets, and `requestedSampleCount`, `sampleCount` and `isSampleCountLowered` the MSAA count. `isPending` is true until a frame with the latest request has been encoded: no frame yet (no view attached, nothing drawn on demand, a device being rebuilt), or the render thread has not applied the request; while pending with no frame, `effective` is empty and every status `.off` except what needs no device (`.unsupportedBuild` for order-independent transparency without `LibraryCapabilities.orderIndependentTransparency`, `.noDepthBuffer` without a depth buffer). A `setRenderFeatures(_:)` with a view attached is resolved by the next frame, also on demand. "In effect" does not mean the frame had work for the feature (order-independent transparency is `.on` in a frame without blended materials); what each pass did is `renderStats`. The report of a frame encoded with other native hooks than those now installed is cleared when the render thread applies the new hooks, but `isPending` cannot see a hooks change that has not been applied yet.

```swift
try engine.setRenderFeatures([.occlusionCulling, .orderIndependentTransparency])
// ... after the next frame:
let report = engine.effectiveRenderFeatures
if !report.isPending, report.status(of: .orderIndependentTransparency) == .unsupportedBuild {
    // The linked library cannot do it (for example in the simulator): sorted blending is used.
}
```

```swift
let engine = try Engine(configuration: EngineConfiguration(renderFeatures: [.depthPrepass]))
try engine.setRenderFeatures([.occlusionCulling, .tiledLighting])
try engine.setAmbientOcclusion(AmbientOcclusion(radius: 0.5, intensity: 1))
try engine.setLevelsOfDetail([LevelOfDetail(mesh: lowSphere, distance: 30)],
                             cullDistance: 120, of: node)
try engine.setLODBias(0.5)
print(engine.renderStats.prepassDrawCalls)
```

**Local lights.** `makeLight(_:)` adds a point or spot light (`LocalLight.point(at:color:intensity:range:)`, `LocalLight.spot(at:direction:innerAngle:outerAngle:color:intensity:range:)`) and returns a `Light` handle; `setLight(_:of:)` replaces it (it may change kind) and `destroy(_:)` removes it. A light falls off with the inverse square of the distance and fades to zero at its `range`, which must be positive: the engine skips a light whose range does not reach the view. The colour and intensity must not be negative; a spot light's direction must be non-zero (the engine normalises it) and its half-angles satisfy `0 <= innerAngle <= outerAngle <= .pi / 2`. Anything else throws `.invalidArgument` before anything is queued. Each frame shades with the 16 nearest lights that reach the view, or up to 256 with `.tiledLighting`; `renderStats.localLights` counts them. Local lights cast no shadows through the package. The built-in lit shader is lit by them, and custom shaders through the prelude's light functions.

```swift
let lamp = try engine.makeLight(.point(at: [0, 2, 1], color: [1, 0.8, 0.6], intensity: 3, range: 6))
let torch = try engine.makeLight(.spot(at: [0, 4, 0], direction: [0, -1, 0], innerAngle: 0.3,
                                       outerAngle: 0.6, intensity: 10, range: 9))
try engine.setLight(.point(at: [1, 2, 0], intensity: 3, range: 6), of: lamp)
try engine.destroy(torch)
```

**Camera.** The world is right-handed with +Y up and the camera looks down -Z. `setPerspective(fovY:near:far:)`, `setOrthographic(height:near:far:)`, `lookAt(eye:target:up:)`. The orbit controller: `setOrbit(target:distance:yaw:pitch:)`, `setOrbitLimits`, `orbitRotate`, `orbitPan`, `orbitZoom`, `frameSphere(center:radius:)`. `screenRay(atPixel:)` returns a world-space `Ray` for picking. `orbitPan`, `frameSphere` and `screenRay` need the view's size and throw `.refused` before the first tick with a sized view.

**Gestures.** `EngineUIView` and `EngineView` install built-in gestures that drive the orbit controller: one finger orbits, two fingers pan, pinch zooms. Turn them off with `.cameraControls(false)` (SwiftUI) or `cameraControls = false` (UIKit), and call the orbit methods yourself. A gesture that fails is reported in the view's `state.lastError`, at most once per gesture; the `.refused` of a pan before the first sized tick is expected and not reported.

**Lights and background.** `setDirectionalLight(direction:color:intensity:)`, `setAmbientLight(color:intensity:)`, `setClearColor(_:)`. Colours are linear.

**Render modes.** `EngineHost.renderMode` is `.onDemand` (the default: a frame only when the scene changed or `requestFrame()` was called; an idle scene submits nothing and the display link pauses) or `.continuous` (a frame per display refresh). It is process-wide. Choose the initial one with `HostConfiguration(renderMode:)`; up to 0.1.x the default was `.continuous` (it changes in the next release, see the [changelog](../CHANGELOG.md)), so an app that needs a frame at every refresh without changing the scene (a time-driven shader, a native hook that animates) must now ask for `.continuous`. In continuous mode, changes made between two ticks are drawn together by the next tick's frame rather than each by a frame of its own; if the display link stops ticking, a change is drawn on its own at most 50 ms after the last tick (one and a half tick periods for steady ticks slower than 30 Hz).

**Per-frame updates.** `EngineView.onFrame { frame in ... }` and `EngineUIView.onFrame` run on the main thread once per tick, before the engine is ticked, so changes made there are drawn in that tick's frame. The view publishes zero drawable geometry before pausing for visibility or size and keeps its surface. A terminal host halt stops ticking. The callback pauses when the view or an ancestor is hidden, when the view has no drawable size, and when the app is inactive. Schedule nonvisual work independently of display ticks. `FrameInfo` has `index`, `timestamp`, `targetTimestamp`, `deltaTime` and `hostTime`. In on-demand mode the display link pauses while the scene is idle, so a callback that animates must change the scene (which resumes it) or call `requestFrame()`.

**Errors.** Every throwing method throws `EngineError`, with a `code` (`.invalidHandle`, `.invalidArgument`, `.wrongThread`, `.unsupported`, `.refused`, `.shaderError`, `.invalidData`, `.panic`, `.internal`), the library's `message` and the `rawStatus`. A handle that was destroyed, or belongs to another engine, throws `.invalidHandle`; it is never undefined behaviour. Problems that only the render thread can find (for example a device rejecting a pipeline) are queued; read them with `engine.drainErrors()`, which returns the messages oldest first. The demo polls it four times a second.

**Cleanup.** `destroy(_:)` exists for every resource type. Releasing the last reference to an `Engine` destroys it and everything it owns; if one of its surfaces is still being retired, the destruction waits for the retirement.

## Threading

Everything in the package that talks to the library is `@MainActor`: `Engine`, `EngineHost`, `EngineView`, `EngineUIView`. The C ABI requires the UI thread (on iOS the main thread) and answers any other thread with `W3D_STATUS_WRONG_THREAD`, changing nothing. The exceptions that may be used from any thread are `EngineHost.abiVersion`, `headerABIVersion`, `version`, `now`, `capabilities` and `verifyABI()`. Calls never block on the GPU, a drawable or the render thread. The engine has one render thread of its own, which applies scene changes in order before it encodes a frame.

## Lifecycle

**The package does this for you (iOS):**

- `Engine.init` installs a process-wide lifecycle observer, once. On will-resign-active it closes GPU submission as the first statement, then reports the inactive phase; on did-enter-background it closes submission as the first statement, then reports the background phase; on will-enter-foreground it reports inactive; on did-become-active it reports active and wakes every view; memory warnings are forwarded. The observer seeds the host with the current application state when it is installed. The first activation can open a surface on its first eligible tick. After the app first leaves the active phase, rendering resumes once the app has been continuously active for the configured `HostConfiguration.settleInterval` (50 ms by default).
- When an `EngineUIView` leaves its window (or SwiftUI dismantles it), it detaches its surface as the very first step. The surface, with strong references to its view and engine, moves to a process-wide reaper. The render thread handles the detach request independently. A one-shot timer polls `w3d_surface_destroy` on the main run loop, initially at display cadence and then every 250 ms while retirement is pending. Polling pauses in the background. Only then is the layer released. A failed generation stays in the reaper at a slower polling rate while GPU completion can still be proven. A confirmed retained generation, or a poisoned render thread with no proof of a drop, keeps the view and engine alive for the rest of the process. The reaper and view update their retirement state before delivering the surface event. Putting a view back opens a new surface after the previous one is released.
- Views pause their display link in on-demand mode while idle and resume it on scene changes, layout changes, `isHidden` changes and lifecycle events. While paused, a main run loop observer checks for visibility changes, including changes to an ancestor. It does not install a periodic timer. Explicit `setNeedsTick()` calls remain available.
- `EngineHost.configure(_:)` is optional. If you use it, call it once, before creating views; a second call throws `.refused`. Otherwise the package configures defaults. The first successful configuration starts Metal compiler prewarm on a utility thread. Set `W3D_PREWARM=0` in the environment before launch to opt out. See [Apple host startup](performance.md#apple-host-startup).

**The app must not:**

- set or read the layer's `drawableSize`, or otherwise drive the `CAMetalLayer` itself: the render thread owns it;
- host two live engine views at the same time. Only one surface can be live per process. A second view waits (its `state.isWaitingForAnotherView` is true and its refusal is `.noView`) until the first view has left its window and its surface has retired; then it opens its own. Hiding the first view does not release its surface: see [Switching between engine views](#switching-between-engine-views);
- discard a view that is still in a window without `tearDown()`;
- build the application with `panic = "abort"` in a Rust profile of its own (the host requires unwinding panics).

If you drive the lifecycle yourself (a custom host, or macOS), see the doc comments of `EngineHost.close(_:)`, `setAppPhase(_:)`, `detach(_:)` and `destroy(_:)`, and [resource-lifecycle.md](resource-lifecycle.md#apple-surface-lifecycle) for the guarantees and the obligations.

`EngineHost.onLifecycleEvent` and `onSurfaceEvent` report every lifecycle notification the observer handles and every surface opened, detached or retired, for logging. They must not call `close` or `setAppPhase`. A surface is reported `.detached` at most once, also when `EngineHost.detach(_:)` is called again before it retires. When `EngineUIView` reports a surface event, it has already given the surface up, so calling `tearDown()` or removing the view from its window inside `onSurfaceEvent` is safe: it detaches and retires nothing twice.

**Capabilities.** `EngineHost.capabilities` (a `LibraryCapabilities` set: `.nativeMetal`, `.mslFragment`, `.orderIndependentTransparency`) says what the linked library has compiled in; it is constant for the process and may be read from any thread. In the iOS simulator only `.nativeMetal` is present. Without a capability the API still exists: `setNativeHooks(_:)` and `makeShader(wgsl:mslFragment:name:)` throw `.unsupported`, and `.orderIndependentTransparency` is accepted and ignored. See [capabilities of a build](getting-started.md#capabilities-of-a-build).

### Switching between engine views

One surface exists per process, and the view that holds it keeps it for as long as it stays in its window. Hiding is not leaving: `isHidden` on the view or on an ancestor, `.opacity(0)` and `.hidden()` do not release the surface, so a second view shown in its place waits forever. There is no visibility policy that releases a hidden view's surface and reclaims it when the view is shown again.

To switch from one engine view to another:

- take the old view out of its window: `removeFromSuperview()` in UIKit; in SwiftUI build only the selected view's `EngineView` (`if selected == .scene { EngineView(engine: engine) }`), so that SwiftUI dismantles the other one, instead of keeping both and hiding one;
- or call `tearDown()` on the old view if it will not be shown again.

The new view reports `state.isWaitingForAnotherView == true` (refusal `.noView`) until the old view's surface has retired (once its GPU work has finished), and then opens its surface by itself. Show a placeholder while the flag is true; `onStateChange` tells you when it changes.

Read `state.lastError` in the same callback. Besides a failed tick it now also carries an error from a built-in camera gesture, for example `.invalidHandle` when a gesture reaches a view whose engine was destroyed during a switch. A gesture reports at most one error per gesture and never the transient `.refused` of a gesture before the view's first sized tick; the next successful tick clears it.

UIKit:

```swift
func show(_ next: EngineUIView, replacing current: EngineUIView?) {
    current?.removeFromSuperview()  // Gives up the surface; it retires in the background.
    next.onStateChange = { [weak self] state in
        self?.placeholder.isHidden = !state.isWaitingForAnotherView
    }
    container.addSubview(next)      // Opens a surface once the old one has retired.
}
```

SwiftUI:

```swift
struct ContentView: View {
    enum Tab { case scene, preview }
    @State private var selected = Tab.scene
    @State private var waiting = false
    let sceneEngine: Engine
    let previewEngine: Engine

    var body: some View {
        ZStack {
            // Exactly one EngineView exists at a time: not .opacity(0) or .hidden().
            if selected == .scene {
                EngineView(engine: sceneEngine)
                    .onStateChange { waiting = $0.isWaitingForAnotherView }
            } else {
                EngineView(engine: previewEngine)
                    .onStateChange { waiting = $0.isWaitingForAnotherView }
            }
            if waiting { ProgressView() }
        }
    }
}
```

## Diagnostics

**`EngineHost.status`** (`HostStatus`): the current `surface` handle, `presented` (frames presented by it), `lastPresentNanoseconds`, `state` (`SurfaceState`: `none`, `opening`, `running`, `resizePending`, `surfaceLost`, `deviceLost`, `detaching`, `dropped`, `droppedWithError`, `retained`), `halt` and `live` (GPU submission is admitted). Only `Halt.none` renders; `quarantined`, `retained`, `failed` and `poisoned` are progressively worse.

`HostStatus.startupOpened`, `startupDevice` and `startupPresented` are optional `TimeInterval` values for the first epoch-opening tick, first successful rendering device open and first host-reported frame present call. They measure seconds from the first successful host configuration, with millisecond resolution and a cap of 65.535 s. Each is `nil` until reported and stays fixed for the life of the process. Older status JSON records decode missing marks as `nil`. To timestamp subsequent presents, use `lastPresentNanoseconds` on the host's uptime clock. See [Apple host startup](performance.md#apple-host-startup).

**`EngineHost.diagnostics`** (`Diagnostics?`, nil until the render thread has published): plain counters for checking the lifecycle guarantees. The ones to watch:

| Counter | Meaning | Expected |
|---|---|---|
| `commitsAfterClose` | Command buffers committed after submission was closed | 0 |
| `commitsOutsideSections` | Command buffers committed outside an admitted section | 0 |
| `unseen` | Command buffers created on a thread the observer does not watch | 0 |
| `forwarded` | Messages the observed queue forwarded without recording | 0 |
| `createdAfterClose` | Command buffers created after submission was closed | 0 |
| `handlerFailures` | Failures in the observer's completion handlers | 0 |
| `surfacesRetained` | Surfaces kept for the rest of the process because completion could not be proven | 0 |
| `buffersErrored` | Command buffers whose GPU work ended with an error | 0 |
| `deviceLosses` | Lost devices | 0 in normal operation |

The first four must stay 0 whatever the app does. `framesDropped` counts frames that were encoded but not admitted and so dropped uncommitted; that happens once at every resign and is not an error. The `last*` fields describe the most recently closed epoch (committed, scheduled, finished, timings, close reason) and let a test audit a background entry after the fact. `diagnostics.jsonString`, `status.jsonString` and `engine.stats.jsonString` give one line of JSON each.

`engine.stats` (`EngineStats`) has per-engine counters: `framesEncoded`, `framesDropped`, `commandsApplied`, `errorsQueued`, `uploadBytesTotal`, and for the most recent frame `drawCalls`, `instances`, `triangles`, `nodesDrawn`, plus the MSAA `sampleCount` in use. `engine.renderStats` (`RenderStats`) has the most recent frame's optional pass counters and the host's frame timings. `jsonString` gives either stats value as one line of JSON.

For the engine that owns the current surface, `frameCPUMicrosecondsP50`, `frameCPUMicrosecondsP95`, `frameGPUMicrosecondsP50` and `frameGPUMicrosecondsP95` report frame time percentiles over up to 128 presented frames in the process. Each timing is zero until it has a sample and for engines without the current surface. When decoding older JSON, missing or null timing fields are zero. See [Apple host frame timings](performance.md#apple-host-frame-timings).

`uploadPeakKiB` reports the largest upload in one frame for the engine. `deferredKiB` and `deferredPeakKiB` report the current and peak upload data retained from dropped frames. The three fields contain whole KiB, saturated at `UInt32.max`. Older JSON records decode missing or null upload fields as zero. See [the simulator upload stress measurements](performance.md#apple-host-upload-stress).

## The C ABI

The header [`include/w3d_engine.h`](../include/w3d_engine.h) is authoritative; it compiles as C99 and as C++, and is imported by Swift as the module `WGPU3DEngineFFI` (module map: [`include/module.modulemap`](../include/module.modulemap)). Its conventions:

- **Threads.** Unless a function says otherwise it must be called on the UI thread: on iOS the main thread, elsewhere the first thread that calls into the host. A call from another thread changes nothing and returns `W3D_STATUS_WRONG_THREAD`. No function waits for GPU work, a drawable or a frame; `w3d_engine_poll_error` may wait briefly for a lock the render thread holds while it hands over messages.
- **Handles.** Opaque 64-bit values; 0 is never valid. A destroyed or unknown handle is rejected with `W3D_STATUS_INVALID_HANDLE`.
- **Ownership.** The library takes its own copy of accepted payloads (vertices, indices, pixels, shader source, parameter blocks) before the call returns. Output parameters are written only when the call returns `W3D_STATUS_OK`, unless stated otherwise.
- **Errors.** Functions return a `W3DStatus`. After a failure `w3d_last_error_message` describes it for the calling thread. A Rust panic never crosses the boundary; it is reported as `W3D_STATUS_PANIC`. Errors found later on the render thread are read with `w3d_engine_poll_error`.
- **Mathematics.** Column-major `float[16]` matrices, right-handed, +Y up, camera looking down -Z, radians, linear RGBA colours unless stated, screen positions in pixels from the top-left corner.
- **Raw bytes.** Every byte of a buffer given as raw bytes (and the pixels, vertices and parameter blocks of descriptions) must be initialized, padding included, and stay unchanged for the duration of the call.
- **Queue budget.** When a payload would take the waiting changes past 512 MiB, the call returns `W3D_STATUS_REFUSED` with the counts in `w3d_last_error_message`. A single oversized payload is allowed when nothing waits. Queue refusal occurs before reading the payload, allocating its copy or checking its content. Errors such as a wrong thread, unknown handle or invalid range retain their precedence. `w3d_mesh_create_primitive` reads up to four float parameters before checking the budget for its generated mesh. Failure to allocate a payload copy also returns `W3D_STATUS_REFUSED`.
- **Trust tiers.** The scene functions are restricted: they never hand out a device, a command queue or anything that leads to one. Native hooks (`w3d_engine_set_native_hooks`) are trusted: they receive the `id<MTLDevice>` and Metal encoders, and their contract is the application's to keep. MSL fragment stages are trusted input. See the header's preamble and [extension tiers](architecture.md#extension-tiers).
- **Versioning.** `w3d_abi_version()` returns the revision of the linked library (this header: `W3D_ABI_VERSION` 1). Compare before calling anything else; a mismatch means the header and the library do not belong together. `Engine.init` does this check in Swift. What the build has compiled in is `w3d_library_capabilities()`, which does not change the revision.

Calling sequence for a host that does not use the Swift package:

1. Compare `w3d_abi_version()` with `W3D_ABI_VERSION`.
2. Optionally call `w3d_host_configure` before the first tick to select settings and start prewarm. If skipped, the first valid `w3d_engine_tick` configures the host with defaults and the render mode selected so far. A second configuration call is refused.
3. Report the application phase with `w3d_host_app_phase` at launch and on every change. On will-resign-active and did-enter-background call `w3d_host_close` as the very first statement, then report the phase. Memory warnings go to `w3d_host_memory_warning`.
4. `w3d_engine_create`, then create resources and nodes.
5. On every display refresh call `w3d_engine_tick` with the view's `CAMetalLayer` and a `W3DViewState` (size in pixels, scale, in-window, hidden). A tick opens a surface when the conditions hold and reports it in `W3DTick.opened`; `wants_tick` says whether to keep ticking. Never change the layer's drawable size.
6. When the view leaves its window, call `w3d_surface_detach` as the first statement, keep the view alive, and keep ticking.
7. Poll `w3d_surface_destroy` on later ticks until it returns `W3D_DESTROY_RETIRED` or `W3D_DESTROY_RETIRED_WITH_ERROR`; `W3D_DESTROY_REFUSED` means the render thread has not dropped the surface yet.
8. `w3d_engine_destroy` returns `W3D_STATUS_REFUSED` while a surface of the engine is not retired yet; retry later.

The Swift package implements this sequence in `EngineUIView`, `LifecycleObserver` and `SurfaceArbiter`.

To opt in at creation, set `W3DEngineConfig.upload_budget_16mib` to a value from 1 to 255 in units of 16 MiB. Zero disables it. The field occupies byte 6, which was previously reserved. `W3DEngineConfig` is 8 bytes with 4-byte alignment. Code that initializes the reserved array by name must use its new length of one.

`w3d_host_status` writes three startup fields into the former `W3DHostStatus.reserved[6]` bytes. The ABI stays at revision 1. The status is 40 bytes with 8-byte alignment. `startup_opened_ms`, `startup_device_ms` and `startup_presented_ms` are `uint16_t` fields at byte offsets 34, 36 and 38. They report whole milliseconds rounded down and clamped to 1–65,535 ms, measured from the first successful host configuration. Zero indicates a milestone still to be reported. Code that names `reserved` must migrate to the named fields. See [Migrating host status](../CHANGELOG.md#migrating-host-status).

The renderer's optional passes are reached with `w3d_engine_set_render_features` (a mask of `W3DRenderFeature` values, any time after `w3d_engine_create`; unknown bits return `W3D_STATUS_INVALID_ARGUMENT`; `w3d_engine_effective_render_features` fills a `W3DRenderFeatureReport` with what the most recent frame ran, a `W3DFeatureStatus` per feature and `pending` while the latest request has not been through a frame, returning `W3D_STATUS_OK` also then), `w3d_scene_set_ambient_occlusion` (intensity 0 turns it off) and `w3d_node_set_lod` (an array of `W3DLodLevel`, mesh and distance, a cull distance, 0 for none, and the hysteresis fraction, 0 to 0.5; no levels and no cull distance remove them) and `w3d_scene_set_lod_bias` (positive; 1 by default). Local lights are scene resources like nodes: `w3d_light_create` takes a `W3DLightDesc` (`kind` a `W3DLightKind`, `W3D_LIGHT_KIND_POINT` or `W3D_LIGHT_KIND_SPOT`; position, colour, intensity, a positive range, and for a spot light a direction and two half-angles; `reserved` is ignored) and writes a `W3DLight` handle, `w3d_light_update` replaces the description and `w3d_light_destroy` removes the light. An invalid description returns `W3D_STATUS_INVALID_ARGUMENT` and changes nothing.

`w3d_engine_render_stats` returns the most recent frame's optional pass counters. The engine that owns the current surface also receives the process's rolling frame timings for up to 128 presented frames. A timing field reads zero before its first sample and on other engines. Upload counters use whole KiB and saturate at `UINT32_MAX`. Under ABI 1, `W3DRenderStats` is 64 bytes with 4-byte alignment. The final seven fields occupy former reserved slots. Remove references to the old `reserved` member when updating C or Rust code.

| ABI 1 field | Byte offset | C and Rust storage | Swift property |
|---|---:|---|---|
| `startup_opened_ms` | 34 | 16-bit unsigned ms | `startupOpened` |
| `startup_device_ms` | 36 | 16-bit unsigned ms | `startupDevice` |
| `startup_presented_ms` | 38 | 16-bit unsigned ms | `startupPresented` |
| `frame_cpu_p50_us` | 36 | 32-bit unsigned µs | `frameCPUMicrosecondsP50` |
| `frame_cpu_p95_us` | 40 | 32-bit unsigned µs | `frameCPUMicrosecondsP95` |
| `frame_gpu_p50_us` | 44 | 32-bit unsigned µs | `frameGPUMicrosecondsP50` |
| `frame_gpu_p95_us` | 48 | 32-bit unsigned µs | `frameGPUMicrosecondsP95` |
| `upload_peak_kib` | 52 | 32-bit unsigned KiB | `uploadPeakKiB` |
| `deferred_kib` | 56 | 32-bit unsigned KiB | `deferredKiB` |
| `deferred_peak_kib` | 60 | 32-bit unsigned KiB | `deferredPeakKiB` |

The first three offsets are relative to `W3DHostStatus`. [Swift diagnostics](../swift/Sources/WGPU3DEngine/Diagnostics.swift) convert milliseconds to seconds and zero to `nil`. All other offsets are relative to `W3DRenderStats`. [Swift render statistics](../swift/Sources/WGPU3DEngine/RenderFeatures.swift) preserve their units. The [header conformance tests](../crates/engine-ffi/tests/header_conformance.rs) check both layouts independently against fixed offsets and the C compiler.

## Renderer profiles and cadence

Use `RendererProfile` to queue a change to render settings, shadow configuration, lighting and scoped resource limits. The default Swift profile requests 4× MSAA, Depth32Float, frustum culling, the world-space light grid and no shadow maps or tone mapping. A SwiftUI view can opt into timed display-link requests with `cadencePolicy`. UIKit sets the same property on `EngineUIView`.

```swift
var profile = RendererProfile()
profile.policy.sampleCount = 1
profile.shadows.directionalMapSize = 1024
let revision = try engine.setRendererProfile(profile)
let view = EngineView(engine: engine).cadencePolicy(CadencePolicy(.saver30))
```

After the view has rendered, read `engine.renderDiagnostics`. Use `requestedRevision` and `appliedRevision` to match the returned revision and check `isPending`, `refusal` and `frame`. A matching Apple frame reports upload admission. Read the effective sample count, feature and light fallback in that frame, and query `engine.rendererCapabilities` for device facts after observation. Capabilities can refresh after recovery even while the latest profile remains refused. Use the revision and refusal together with the frame field to check acceptance. The profile's ordinary GPU byte cap is refused asynchronously. A hard deferred-upload limit requires retained CPU copies, and an explicit upload target must be positive. Keep `engine.renderFeatures` for its legacy setter values and read the matching profile frame for a profile's effective features.

Use `engine.makePBRMaterial(PBRMaterialDescriptor(...))` for metallic-roughness factors and individually named base, metallic-roughness, normal and occlusion textures. Use `engine.makeMaskMaterial(AlphaMaskMaterialDescriptor(...))` for an opaque Standard cutout. PBR can also opt into an alpha cutoff under opaque blending. Cutoffs must be greater than zero and no greater than one. Set `engine.setCastsShadows(_:of:)` on each node whose casting needs to change. Colour edits on those typed materials preserve the other factors and the cutoff.

Use `.fixed` for a stable cadence request and `.adaptive` to permit a temporary power- or thermal-driven reduction. A timed `CadencePolicy(.onDemand)` lets the owning view pause its display link once idle, even if the process-wide legacy render mode is continuous. Changes and `engine.requestFrame()` wake it. A foreign layer cannot apply the owning view's cadence. Clear the SwiftUI or UIKit cadence policy to return to legacy ticks. For a custom UIKit or macOS display-link driver, pair its timestamps with `DisplayLinkTiming.sample`, then call `Engine.tick(layer:view:cadence:)` with a `CadenceTick`. Read `EngineHost.cadenceStatus` for tick, admission, submission, commit, completion and present-call counters. Availability of actual presentation is separate. See [cadence policies and lifecycle](mobile-rendering.md#set-an-apple-cadence).

### Post-processing profile settings

For the current view, configure ambient occlusion on the scene and queue the post settings together with a renderer profile. Start from the profile your app already uses so unrelated settings stay explicit.

```swift
var profile = RendererProfile()
profile.policy.toneMapping = .reinhard
try engine.setAmbientOcclusion(AmbientOcclusion())
let post = PostProcessingSettings(
    ambientOcclusionResolution: .half,
    bloomMaxLevels: 2,
    bloom: BloomSettings(intensity: 0.25),
    exposure: 0.75
)
let revision = try engine.setRendererProfile(profile, post: post)
```

On a subsequent view update, read the matching revision from one coherent `postDiagnostics` snapshot.

```swift
if let report = engine.postDiagnostics,
   report.profile.requestedRevision == revision,
   report.profile.appliedRevision == revision,
   let frame = report.frame {
    print(frame.ambientOcclusion?.rawExtent as Any, frame.bloom?.levels as Any)
    print(report.profile.frame?.features?.toneMapping as Any)
}
```

The SSAO setting controls estimator size. `setAmbientOcclusion` controls activation independently. Bloom requires a compatible built-in tone mapper and supported HDR work. A nil bloom setting or zero bloom intensity disables bloom work. The bloom mip cap accepts 1 through 7 and the chosen extent can limit the recorded levels further. Exposure is a finite nonnegative multiplier. The diagnostic reports its configured value, with effective tone mapping reported separately. Pending, refused and stale requests have no matching post frame. An absent SSAO or bloom work field can also reflect an inactive effect or fallback. Check the matching profile's feature report before treating a request as effective.

When restoring defaults after an explicit post override, call the plain `setRendererProfile(_:)` with the desired render policy. It restores Apple post defaults after an accepted override. Restore scene AO separately with `setAmbientOcclusion(nil)` if the previous scene had AO off. Legacy render-feature state remains available through `renderFeatures`. Use the profile or post diagnostics for the effective frame.

### Versioned C controls

The profile, material and cadence calls are additive within ABI 1. Build against the header and XCFramework from the same revision. Zero-initialize each top-level structure with natural alignment, fill its `size` and set its `version` to `W3D_MOBILE_STRUCT_VERSION`. This applies to writable query outputs as well. Leave reserved fields and unused optional fields zero. Set the relevant presence bit for each supplied optional input.

```c
W3DStatus set_single_sample_profile(W3DEngine engine, uint64_t *revision) {
    W3DRendererProfile profile = {0};
    profile.size = sizeof profile;
    profile.version = W3D_MOBILE_STRUCT_VERSION;
    profile.sample_count = 1;
    profile.depth_format = W3D_PROFILE_DEPTH_DEPTH32_FLOAT;
    profile.render_flags = W3D_PROFILE_FRUSTUM_CULLING;
    profile.shadow_map_size = 1024;
    profile.shadow_cascades = 3;
    profile.shadow_distance = 20.0f;
    profile.shadow_split_lambda = 0.75f;
    profile.shadow_cascade_blend = 0.1f;
    profile.shadow_depth_bias = 1.0f;
    profile.shadow_normal_bias = 1.5f;
    return w3d_engine_set_renderer_profile(engine, &profile, revision);
}
```

After queuing a change, check `w3d_engine_render_diagnostics` for availability, refusal, pending state and a reported frame whose applied revision matches the request. `w3d_engine_renderer_capabilities` reports independent device facts and can refresh after a refusal without changing the request outcome. Extended forward lighting can appear as `W3D_FEATURE_STATUS_IMPLIED` in the effective feature report when the tiled-lighting request bit is clear. An implied bit does not keep matching legacy frame settings pending. Read the profile lighting report for the actual route and fallback. Use `w3d_material_create_pbr` and `w3d_material_create_mask` with initialized typed descriptors, and pass byte 0 or 1 to `w3d_node_set_casts_shadows`.

For timed ticks, sample `w3d_host_now_ns()` near a `CACurrentMediaTime()` reading on the UI thread. Convert the display-link timestamp and target timestamp to signed nanosecond offsets from the application sample. Supply the positive link period separately in `W3DCadenceTick`. Call `w3d_engine_tick_timed` with the usual view state and tick output. Follow `W3DTick.wants_tick` for the owning view. After timed OnDemand goes idle, arrange for explicit requests and scene changes to resume ticking. Use `w3d_engine_tick` on the next owner tick to restore legacy pacing. Use `w3d_host_cadence_status` with its availability flags and live owner identity. Compare changes in process-wide counters over an interval belonging to the same owner.

For explicit post-processing overrides, pass `W3DPostSettings` to `w3d_engine_set_renderer_profile_with_post`. Set `W3D_POST_SETTINGS_BLOOM` when supplying the four bloom parameters. Exposure is a nonnegative linear multiplier and is used with tone mapping. Ambient occlusion activation still comes from `w3d_scene_set_ambient_occlusion`. Query `w3d_engine_post_diagnostics` for a coherent profile snapshot, configured exposure and available SSAO and bloom work. Check the matching frame and presence bits before reading each result. A refused request keeps the active settings. A subsequent accepted plain profile restores Apple post defaults after an explicit override.

## The demo app

[`examples/ios-demo`](../examples/ios-demo) is a SwiftUI app that uses the package (scene, custom shader, storage buffer, instancing, gestures, an overlay of status and diagnostics, a self-test). Its [README](../examples/ios-demo/README.md) has the details. In short:

```sh
tools/build/build-xcframework.sh          # from the repository root
cd examples/ios-demo
xcodegen generate
```

Simulator:

```sh
xcodebuild -project WGPU3DDemo.xcodeproj -scheme WGPU3DDemo \
    -destination 'platform=iOS Simulator,name=<simulator name>' -derivedDataPath build build
xcrun simctl install booted build/Build/Products/Debug-iphonesimulator/WGPU3DDemo.app
xcrun simctl launch --console-pty booted org.example.wgpu3d.demo --self-test
```

Device. The bundle identifier in the project is a placeholder and no team is set; pass your own on the command line:

```sh
xcodebuild -project WGPU3DDemo.xcodeproj -scheme WGPU3DDemo \
    -destination 'platform=iOS,id=<device id>' -derivedDataPath build \
    -allowProvisioningUpdates DEVELOPMENT_TEAM=<team id> \
    PRODUCT_BUNDLE_IDENTIFIER=<your.bundle.id> build
```

Launch arguments: `--self-test` runs the 23-step automated self-test and prints `W3D-SELFTEST PASS {...}` or `W3D-SELFTEST FAIL {...}`; `--log-diagnostics` appends one JSON record per line to `Documents/w3d-diagnostics.jsonl` in the app's container and prints it to stdout with the prefix `W3D-DIAG ` (on by default in Debug builds); `--no-log-diagnostics` turns it off. The app enables file sharing, so the log is visible in the Files app and in Finder, or can be copied with `xcrun devicectl device copy from --domain-type appDataContainer ...`.

## Troubleshooting

**`no such module 'WGPU3DEngineFFI'`** (or a missing binary target path). The XCFramework has not been built: run `tools/build/build-xcframework.sh` from the repository root. `swift build` and `swift test` on the Mac additionally need the macOS slice, so do not pass `--ios-only`.

**The build script reports missing Rust targets.** Install what it prints, for example `rustup target add aarch64-apple-ios aarch64-apple-ios-sim x86_64-apple-ios aarch64-apple-darwin`. It also needs `cargo`, `rustup`, `xcodebuild`, `xcrun`, `lipo`, `strip`, `python3`, `grep` and `sort` on the path.

**Signing errors when building the demo for a device.** The project ships with no development team and a placeholder bundle identifier. Pass `DEVELOPMENT_TEAM=<team id>` and `PRODUCT_BUNDLE_IDENTIFIER=<your.bundle.id>` (with `-allowProvisioningUpdates`), or set them in Xcode under *Signing & Capabilities*.

**`EngineError` with code `.unsupported` mentioning ABI revisions.** The linked library and the header differ: rebuild the XCFramework from the same checkout.

**A second engine view shows nothing.** Only one surface can be live per process; the second view waits until the first has left its window and its surface has retired. A first view that is only hidden keeps the surface: remove it from its window or call `tearDown()` (see [Switching between engine views](#switching-between-engine-views)).

**`swift test` fails with `XCFrameworkFreshnessTests`.** Run `tools/build/check-xcframework.sh` for details about a stale or invalid stamp, a missing or incorrect slice or architecture, or incorrect fingerprint markers. Rebuild with `tools/build/build-xcframework.sh`, including for local libraries made before embedded markers were added. For a change that only touches Rust comments or inline tests, `W3D_ALLOW_STALE_XCFRAMEWORK=1` turns the test failure into a skip.

**The view stays black.** Read `EngineUIView.state` (or the demo overlay): `refusal` says why no surface opened (`.unsettled`: after a resignation, the app has yet to complete the continuous-active interval; `.noView`: not in a window, hidden, no size, or another view holds the surface; `.halted`: see `halt`), and `engine.drainErrors()` returns problems found on the render thread.
