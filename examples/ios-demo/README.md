# iOS demo

A SwiftUI app that shows the engine through the `WGPU3DEngine` Swift package:

* a ground plane, lit primitives, an instanced ring of 72 boxes and a cube with a procedural
  checker texture;
* a "field" drawn by an application WGSL shader that reads an application storage buffer and a
  custom vertex attribute, both rewritten from the view's frame callback every frame;
* a row of five beacons that share one mesh and one material, each coloured by its own
  per-node immediate data (`var<immediate>`, set with `setImmediates(_:of:)` every frame; the
  app configures the host with `HostConfiguration(immediateSize: 16)`);
* for the self-test's render-feature steps, a coarser version of the blue sphere (its level of
  detail) and a translucent pane drawn by the built-in lit shader, hidden until a step shows it;
* orbit (one finger), pan (two fingers) and zoom (pinch);
* an overlay with the surface state, presented frames, draw statistics, the counters of the
  renderer's optional passes (`RenderStats`) and the host's lifecycle counters, and buttons for the render mode (continuous / on demand), the animation and
  detaching / re-attaching the engine view.

<img src="../../docs/images/ios-demo-simulator.png" width="240" alt="iOS demo in the simulator">

iOS simulator screenshot. Integration guide: [docs/swift-integration.md](../../docs/swift-integration.md); what was run on simulator and device: [docs/verification.md](../../docs/verification.md).

## Build

Requirements: Xcode with the iOS SDK, [xcodegen](https://github.com/yonaskolb/XcodeGen), and
rustup with the iOS targets (`rustup target add aarch64-apple-ios aarch64-apple-ios-sim
x86_64-apple-ios`).

```sh
# 1. Build the static library and the XCFramework (from the repository root).
tools/build/build-xcframework.sh

# 2. Generate the Xcode project.
cd examples/ios-demo
xcodegen generate

# 3. Open it.
open WGPU3DDemo.xcodeproj
```

### Simulator

Pick an iPhone simulator and run. From the command line:

```sh
xcodebuild -project WGPU3DDemo.xcodeproj -scheme WGPU3DDemo \
    -destination 'platform=iOS Simulator,name=<simulator name>' -derivedDataPath build build
xcrun simctl install booted build/Build/Products/Debug-iphonesimulator/WGPU3DDemo.app
xcrun simctl launch --console-pty booted org.example.wgpu3d.demo --self-test
```

### Device

The bundle identifier `org.example.wgpu3d.demo` is a placeholder and no development team is
set. In Xcode, select the `WGPU3DDemo` target, then *Signing & Capabilities*: choose your team
and a bundle identifier of your own. Or pass both on the command line:

```sh
xcodebuild -project WGPU3DDemo.xcodeproj -scheme WGPU3DDemo \
    -destination 'platform=iOS,id=<device id>' -derivedDataPath build \
    -allowProvisioningUpdates DEVELOPMENT_TEAM=<team id> \
    PRODUCT_BUNDLE_IDENTIFIER=<your.bundle.id> build
xcrun devicectl device install app --device <device id> \
    build/Build/Products/Debug-iphoneos/WGPU3DDemo.app
xcrun devicectl device process launch --console --device <device id> <your.bundle.id> \
    --self-test --log-diagnostics
```

## Launch arguments

| Argument | Effect |
|---|---|
| `--log-diagnostics` | Append one JSON record per line to `Documents/w3d-diagnostics.jsonl` and print it to stdout prefixed with `W3D-DIAG `. On by default in Debug builds. |
| `--no-log-diagnostics` | Turn the log off. |
| `--self-test` | Run the automated self-test (below) after launch. |
| `--bench` | Run every benchmark phase (the scene rendered continuously with one optional pass configuration at a time, each marked with an `os_signpost` interval named `bench-phase`) and print `W3D-BENCH DONE {...}`. Ignored with `--self-test`. |
| `--bench-phase NAME` | Run one benchmark phase: `baseline`, `depth-prepass`, `ambient-occlusion`, `lod-coarse`, `occlusion-culling`, `tiled-lighting`, `local-lights`, `tiled-local-lights`, `glass-sorted`, `glass-oit`, `all`, `baseline-again`. For a Metal System Trace per phase; see [GPU time of the optional passes](../../docs/performance.md#gpu-time-of-the-optional-passes-iphone-18-pro). |
| `--fixed-scene` | Run the steady-state timing benchmark with the camera and animation fixed. `tools/ci/ios-fixed-scene.py` launches the app with it. |
| `--release-cpu-copies` | Let the engine drop its CPU copies once they are uploaded. |
| `--stress-textures N`, `--stress-reupload`, `--stress-no-mipmaps`, `--upload-budget-mib N` | Upload load and budget; see [Upload stress](#upload-stress). `--stress-reupload` replaces one large texture every second. |

The log records every lifecycle notification (with diagnostics and host status before and after
the handler's host calls), every state or halt change, every surface opened, detached and
retired, memory warnings, and one snapshot per second while the app is active. When the app
becomes active after a background entry it writes a `resume-summary` record with the figures of
the last closed epoch, so a background entry can be audited afterwards. Every line is
synchronised to disk before the next statement runs. The file is visible in the Files app and
in Finder (the app enables file sharing), or can be copied with
`xcrun devicectl device copy from --domain-type appDataContainer ...`.

For the two notifications that close GPU submission (will-resign-active, did-enter-background)
nothing may run before the close, so their `before` snapshot is the latest one taken earlier
(`beforeSource: "cached"`, with `beforeAgeNs`), followed by an `afterClose` snapshot.

## Self-test

`--self-test` runs, on the main thread, each step with a timeout:

1. wait until the surface is running, then until 128 frames are presented;
2. switch to on-demand rendering with the animation off and check that for 2 s nothing is
   presented and no command buffer is committed;
3. change the scene once and check that exactly one frame follows. Start animation from idle,
   wait for 30 presentations, stop animation and check that presentations and commits settle again.
4. back to continuous rendering;
5. wait until the native Metal overlay has encoded 60 more frames and 60 more frames are
   presented, with no render error queued and, on GPUs with tile shaders, the tile kernel run;
6. five times: remove the engine view, wait until its surface is retired, put a new view back,
   wait until it runs and presents;
7. shrink and restore the view (drawable resizes) and check that frames continue on the same
   surface;
8. send a memory warning through `EngineHost.memoryWarning()` and check that frames continue;
9. one at a time, turn on a render feature, wait until its counter in `engine.renderStats` is
   non-zero and 30 more frames are presented, turn it off and wait until the counter is 0 again,
   with no render error queued meanwhile: the depth prepass (`prepassDrawCalls`), ambient
   occlusion (`ambientOcclusionPasses` = 2), a coarser level of detail for the blue sphere
   (`nodesLODReduced`), a cull distance that hides it (`nodesLODCulled`), a level-of-detail bias
   of 10^6 that keeps the coarse level away (`nodesLODReduced` 0, then non-zero again at bias
   1), occlusion culling
   (`occlusionCulledDraws` and `occlusionTestedInstances`), tiled lighting with five coloured
   local lights added for the step (`lightTiles`, and `localLights` must be 5) and
   order-independent transparency with the translucent pane shown (`transparencyDrawCalls`).
   The last needs an Apple GPU's framebuffer fetch and is skipped on the simulator
   (`"skipped": "simulator"`);
10. check the invariants: `commitsAfterClose`, `commitsOutsideSections`, `unseen`, `forwarded`
   and `surfacesRetained` are 0 and the host is not halted.

Each step is logged as a `selftest-step` record. The run ends with a single line,
`W3D-SELFTEST PASS {...}` or `W3D-SELFTEST FAIL {"step": ..., "reason": ...}`, on stdout and in
the log file. The app keeps running afterwards.

The `present-128` step reports `startupOpened`, `startupDevice` and `startupPresented`
under `status`. They measure seconds from the first host configuration to the first
epoch-opening tick, rendering device open and host-reported frame present. The self-test
checks that the marks are present, ordered and unchanged after reattachment. Its final
report includes the same fields under `snapshot.status`.

## Upload stress

Start the demo with several 64 MiB textures. Relaunch with the same workload and a
16 MiB upload budget to see how the peak changes.

```sh
xcrun simctl launch --terminate-running-process booted org.example.wgpu3d.demo \
    --stress-textures 3 --log-diagnostics
xcrun simctl launch --terminate-running-process booted org.example.wgpu3d.demo \
    --stress-textures 3 --upload-budget-mib 16 --log-diagnostics
```

Let each run draw for a few seconds before relaunching. Read `renderStats.uploadPeakKiB`
from the latest `periodic` record in `Documents/w3d-diagnostics.jsonl`. The `launch`
record includes the requested `uploadBudgetMiB` (0 means disabled). A single texture is
larger than the 16 MiB target and still uploads in one frame. The peak includes
writes for its mip chain and other writes made in that frame.

For a comparison using only the base level of each stress texture, add
`--stress-no-mipmaps` to both launches. The `launch` record includes `stressMipmaps`.
