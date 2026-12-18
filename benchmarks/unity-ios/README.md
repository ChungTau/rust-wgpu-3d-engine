# Unity URP vs `rust-wgpu-3d-engine` iOS Benchmark Suite

Isolated Phase 0 benchmark infrastructure comparing `rust-wgpu-3d-engine` (through its public `WGPU3DEngine` Swift package and C ABI) against a pinned Unity 6.7 LTS (`6000.7.0f1`) URP Metal/IL2CPP reference implementation on physical iOS devices. The scripts drive physical devices only (`devicectl`, `xctrace`); the Rust apps also build and run in the iOS Simulator, which is useful as a smoke test but gives no comparable numbers (see [REPRODUCIBILITY.md](REPRODUCIBILITY.md)).

> **Status of the existing results.** The checkpoint screenshots recorded so far fail the cross-engine image-equivalence gate, so no cross-engine number may be cited until that is understood and re-measured. See [LIMITATIONS.md](LIMITATIONS.md#0-existing-results-fail-visual-equivalence).

[Import Power Profiler evidence](../../docs/energy.md) offline to check two builds of the same engine. The example uses synthetic data and needs no device.

## Goals and Scope

The benchmark suite evaluates runtime end-user iOS applications across four areas:

1. **Rendering performance**: GPU busy intervals, process CPU time per frame (Time Profiler), display-link tick intervals (`p50`/`p95`/`p99`), missed 60/120 FPS deadlines, and sustained scene capacity.
2. **Application startup time**: Cold and warm process launch to first fully rendered, visually correct, interactive 3D frame.
3. **Application download and installation size**: Release App Store thinning estimates, executable/framework/shader/asset breakdown, and post-first-run cache growth.
4. **Whole-device energy consumption and idle behavior**: Apple Power Profiler system power on battery power and strict zero-submission on-demand idle verification.

Editor performance, physics, audio, and gameplay scripting are explicitly out of scope.

## Directory Layout

- `benchmark`: Unified CLI wrapper (`scripts/cli.py`).
- `shared/`: Schemas (run results, visual equivalence), binary payload specification (`.w3dbin` v1), deterministic scene/PRNG/coordinate generators, the suite spec (registered Rust baselines, image-gate thresholds), and capability matrices.
- `rust-ios/`: Independent Swift/XcodeGen benchmark apps (`WGPU3DBenchShell` for S00, `WGPU3DBench` for S01–S09, `WGPU3DBenchUITests` for checkpoint screenshots).
- `unity/`: Pinned Unity `6000.7.0f1` URP Metal/IL2CPP reference project, shaders, C# scene loader, and batch-mode iOS exporter.
- `scripts/`: Environment audit (`doctor.py`), build/deploy automation, `xctrace` XML parsers (`parse_xctrace.py`), the image-equivalence gate (`image_compare.py`), paired statistics (`stats.py`, `compare.py`), and the report generator.
- `tests/`: Unit tests (`unittest`, standard library only).

Python needs no third-party packages. numpy is optional: with it `image_compare.py` is vectorised; without it a pure-Python fallback computes the same quantities, very slowly on full-resolution screenshots (minutes per pair).

All generated manifests, `.w3dbin` payloads, Cargo targets, Xcode DerivedData, archives, Instruments traces, screenshots, raw measurements, and reports are stored outside tracked files in `out/unity-ios-phase0/`.

## Test deployment without a device

Run `python3 -B -m unittest discover -s benchmarks/unity-ios/tests -p test_deploy_commands.py` at the repository root. The tests use a fake runner to check command sequences and cases that must refuse deployment. No Xcode build, device or credentials are needed.

Imports and CLI calls still go through [deploy_ios.py](scripts/deploy/deploy_ios.py). Internal [deployment modules](scripts/deploy/_deployment/) handle installation, the local ledger, launch, collection and checkpoint capture. The tests check the commands the runner would receive. Use real device measurements separately when evaluating a build.

## Quick Start

```sh
./benchmarks/unity-ios/benchmark doctor
./benchmarks/unity-ios/benchmark generate-scenes
./benchmarks/unity-ios/benchmark validate-scenes
./benchmarks/unity-ios/benchmark test
./benchmarks/unity-ios/benchmark build rust-ios
./benchmarks/unity-ios/benchmark build unity-ios
./benchmarks/unity-ios/benchmark build unity-ios --renderer-variant forward_plus   # S07 16/64 lights
./benchmarks/unity-ios/benchmark deploy --engine rust
./benchmarks/unity-ios/benchmark deploy --engine unity
./benchmarks/unity-ios/benchmark capture-checkpoints --destination 'platform=iOS,id=<device UDID>'
./benchmarks/unity-ios/benchmark validate-images --unity-shots <Unity checkpoints run>/screenshots
./benchmarks/unity-ios/benchmark run-pairs --scene S09 --density 1x --trials 10 --metal-trace
./benchmarks/unity-ios/benchmark compare --scene S09 --density 1x
./benchmarks/unity-ios/benchmark report
```

`build rust-ios` builds the Release apps, and `capture-checkpoints` launches that same app, which reads back its own rendered frames (as Unity reads its back buffer), so the gate's screenshots come from the measured binary and show no system overlay. `compare` and `report` fail closed: without a passing visual-equivalence result for the scene, a comparison is `INVALID` and the report marks its headline numbers invalid; the numbers are still shown, labelled `NOT A HEADLINE RESULT`. Rust baselines are registered with `register-baseline` (a committed SHA); an uncommitted engine is measured with `build rust-ios --candidate <label>` (never headline). Two builds of one engine are compared with `compare --a rust:B1 --b rust:B2` (REPRODUCIBILITY.md).

See [METHODOLOGY.md](METHODOLOGY.md), [REPRODUCIBILITY.md](REPRODUCIBILITY.md), and [LIMITATIONS.md](LIMITATIONS.md).

## Licence

The suite is licensed like the rest of the repository, under MIT or Apache-2.0 at your option. The Unity project settings and URP assets under `unity/` (`ProjectSettings/`, `Assets/Settings/`, `DefaultVolumeProfile.asset`, `UniversalRenderPipelineGlobalSettings.asset`) were generated by the Unity Editor from its templates and are included only to reproduce the reference build; building the Unity project requires Unity and is subject to Unity's own terms.
