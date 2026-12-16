# Reproducibility Guide

## Prerequisites

1. Apple Silicon Mac with Xcode 27.2+ and iOS SDK 27.2+.
2. Rust toolchain pinned in `rust-toolchain.toml` (`1.98.1` with `aarch64-apple-ios`, `aarch64-apple-ios-sim`, `x86_64-apple-ios`, `aarch64-apple-darwin`).
3. `xcodegen` (`brew install xcodegen`).
4. Paired physical iOS device (Developer Mode enabled) and an Apple Development signing identity in the macOS Keychain. The scripts do not drive the iOS Simulator (see "Simulator smoke test").
5. For Unity U0: Unity Hub with Unity `6000.7.0f1` (Unity 6.7 LTS) + `iOS Build Support` + `IL2CPP`.
6. Python 3.10+ with the standard library; numpy optional (faster image comparison).

`benchmark doctor` records what this machine has (`out/unity-ios-phase0/environment/doctor.json`); `benchmark report` lists the blockers it found.

## Worktree & Build Isolation

All benchmark artifacts are isolated inside `out/unity-ios-phase0/` (ignored by git):
- `CARGO_TARGET_DIR=out/unity-ios-phase0/builds/cargo-target`
- `DerivedData=out/unity-ios-phase0/builds/DerivedData`
- `manifests=out/unity-ios-phase0/manifests`
- `runs=out/unity-ios-phase0/runs/<run-id>/`
- `comparisons=out/unity-ios-phase0/comparisons/` (visual-equivalence gates, `compare-*.json`)

## Building the Rust Apps

`benchmark build rust-ios` runs `tools/build/build-xcframework.sh --release`, which on `main` builds the fat-LTO profile `dist-naga-z` (the script's `default_profile`; a four-slice build takes about 1.5 to 2.5 minutes on an M5 Pro, roughly twice the old non-LTO build) and then runs the link matrix (`tools/build/link-matrix.sh`). The archives are not stripped: that is the script's default on `main` (finding H4 is fixed), so no `--no-strip` workaround is needed; the app strips its own executable in Release. `--profile NAME` passes another Cargo profile through (`release` for the previous non-LTO archive, for comparisons only).

The build then runs `build-xcframework.sh --check-lto` on the device slice and writes `out/unity-ios-phase0/builds/rust-build-summary.json`: baseline id (see "Baseline labels"), full SHA, `engine_dirty` (see "Engine inputs"), the XCFramework's provenance, the profile (as the script printed it) and the LTO check. `deploy`/`run` take every Rust label from this summary, so rebuild after changing commits.

### Engine inputs

`engine_dirty` is true when the working tree has a modified, staged or untracked (not ignored) file under `crates/`, `include/`, `swift/`, `vendor/`, `shaders/`, `tools/build/` or `.cargo/`, or `Cargo.toml`, `Cargo.lock`, `Package.swift` or `rust-toolchain*` at the root (`build_rust_ios.is_engine_input`). These are what the XCFramework and the `WGPU3DEngine` package the apps link are built from. Other changes (`docs/`, `CHANGELOG.md`, `README.md`, `examples/`, other `tools/`, `benchmarks/`) do not make the engine dirty; a change under `benchmarks/` is recorded as `suite_dirty`. A dirty engine makes every comparison of the build `PROVISIONAL`.

### Reusing the XCFramework (`--skip-xcframework`)

Each XCFramework build writes `out/unity-ios-phase0/builds/xcframework-stamp.json`: the SHA and `engine_dirty` it was built from, the profile, and the SHA-256 of every slice archive. `--skip-xcframework` reuses the XCFramework on disk only if that stamp exists, its archive hashes equal the archives on disk, it was built from the current `HEAD` and from an unmodified engine tree; the build is then labelled from the stamp (`provenance: stamp-verified`). Otherwise the build is refused. `--allow-unverified-xcframework` builds anyway, labels the engine version `-unverified`, records the reasons in `provisional_reasons`, and makes every comparison of its runs `PROVISIONAL`; the visual-equivalence gate then binds to that build alone. An XCFramework made by running `tools/build/build-xcframework.sh` directly has no stamp: rebuild through `benchmark build rust-ios`.

### Baseline labels

A build is labelled `B0`/`B1` only if its engine inputs are byte-identical to the registered commit's:

- `HEAD` is the registered SHA: the label is automatic.
- `HEAD` is another commit, for example `main` after this suite was merged on top of B1 (`2b27ad8`): the build is refused unless `--baseline-id B1` is given **and** `git diff --name-only <B1 SHA> HEAD` lists no engine input. It is then recorded as `baseline_registered: false`, `baseline_sha: <B1 SHA>`, `engine_inputs_identical_to_baseline: true`, and the error message suggests the matching baseline when there is one. So after the merge:
  ```sh
  ./benchmarks/unity-ios/benchmark build rust-ios --baseline-id B1
  ```
- `HEAD` changes an engine input relative to every registered baseline: it is a new engine, and the build is refused whatever `--baseline-id` says. Register a new baseline (a new id and its full SHA in `rust_baselines`, and in `VALID_BASELINES`/`--baseline-id`) before measuring it.

The run records carry the full `git_sha` of the build either way, and the visual-equivalence gate binds to that SHA, so B1 runs of the registered commit and of a later commit with the same engine are different builds for the gate: capture checkpoints with the build you measure.

## Reproducing Rust B1 Results

```sh
./benchmarks/unity-ios/benchmark doctor
./benchmarks/unity-ios/benchmark generate-scenes
./benchmarks/unity-ios/benchmark validate-scenes
./benchmarks/unity-ios/benchmark test
./benchmarks/unity-ios/benchmark build rust-ios --baseline-id B1   # at 2b27ad8 itself the flag is optional
./benchmarks/unity-ios/benchmark deploy --engine rust
./benchmarks/unity-ios/benchmark run --scene S03 --density 10000 --engine rust --metal-trace
./benchmarks/unity-ios/benchmark run --scene S09 --density 1x --engine rust --time-profiler
./benchmarks/unity-ios/benchmark startup --scene S09 --density 1x --engine rust --trials 5
./benchmarks/unity-ios/benchmark idle --scene S09 --density 1x --engine rust
./benchmarks/unity-ios/benchmark report
```

`idle` includes the multi-engine probe for finding M2; on `B1` it must report `m2_regression_observed == false`.

B0 (`bbfd94e`) predates these scripts' provenance recording; its records in `out/` were built with `--no-strip`, which that commit's script needed. Rebuilding B0 with this version of the suite is not supported.

## Cross-Engine Comparison (B1 vs U0)

1. Build and install both engines:
   ```sh
   ./benchmarks/unity-ios/benchmark build unity-ios
   ./benchmarks/unity-ios/benchmark deploy --engine unity
   ```
2. Capture checkpoint screenshots. Rust, with the UI tests (whole-screen captures):
   ```sh
   xcodebuild test -project benchmarks/unity-ios/rust-ios/WGPU3DBench.xcodeproj -scheme WGPU3DBench \
     -destination 'platform=iOS,id=<device UDID>' DEVELOPMENT_TEAM=<team id> \
     -resultBundlePath out/unity-ios-phase0/runs/checkpoints-b1/BenchUITests.xcresult
   ```
   Unity, in the app:
   ```sh
   ./benchmarks/unity-ios/benchmark run --engine unity --mode checkpoints --scene S09 --density 1x
   ./benchmarks/unity-ios/benchmark run --engine unity --mode checkpoints --scene S02 --density default
   ```
   and collect both runs' `screenshots/` into one directory (default `out/unity-ios-phase0/runs/checkpoints-u0/screenshots`).
3. Run the gate. It exports the Rust PNGs from the result bundle (as `S09_1x_CP01.png` and so on), compares every checkpoint and writes `comparisons/visual-equivalence-b1.json`:
   ```sh
   ./benchmarks/unity-ios/benchmark validate-images --baseline B1 \
     --rust-xcresult out/unity-ios-phase0/runs/checkpoints-b1/BenchUITests.xcresult
   ```
   It exits non-zero unless every gated scene passes; per-pair diff images are in `comparisons/diffs-b1/`. The gate file records the Rust build (from `builds/rust-build-summary.json`), the Unity build (`build_id`, the app fingerprint in `builds/unity-build-summary.json`) and the scene manifest hashes as they are when it runs, so run it right after capturing, before rebuilding either engine. `compare` and `report` accept a passing gate only for runs of exactly those builds and scenes; a gate file of schema 2.x is rejected (re-run this step).
4. Paired trials, alternating AB/BA with a pair id per pair:
   ```sh
   ./benchmarks/unity-ios/benchmark run-pairs --scene S09 --density 1x --trials 10 --metal-trace
   ./benchmarks/unity-ios/benchmark run-pairs --scene S09 --density 1x --trials 10 --time-profiler
   ./benchmarks/unity-ios/benchmark compare --scene S09 --density 1x --method xctrace_metal_system_trace
   ./benchmarks/unity-ios/benchmark report
   ```
   `compare` is `INVALID` without a passing gate for the scene, and prints `NOT A HEADLINE RESULT` for anything but `PASS`.

## Simulator Smoke Test (no measurements)

The apps build and run in the iOS Simulator against the current XCFramework (`build/WGPU3DEngineFFI.xcframework`), which checks API compatibility and the app's modes. The numbers (60 FPS display link, a footprint without GPU memory) say nothing about a device.

```sh
cd benchmarks/unity-ios/rust-ios && xcodegen generate
xcodebuild -project WGPU3DBench.xcodeproj -scheme WGPU3DBench -configuration Release \
  -destination 'platform=iOS Simulator,id=<simulator UDID>' -derivedDataPath <scratch> CODE_SIGNING_ALLOWED=NO build
xcrun simctl install <simulator UDID> <scratch>/Build/Products/Release-iphonesimulator/WGPU3DBench.app
xcrun simctl launch --console-pty <simulator UDID> com.wgpu3d.bench.phase0.rust \
  --scene S09 --density 1x --mode idle --multi-engine-idle --run-id sim-idle
```

Pass each launch argument as its own word (`--mode startup`, `--measure 3`); an unknown or merged argument silently falls back to the defaults (`--mode bench`, 6 s). The app prints one `W3D-PHASE0-DONE {json}` line when it is done; it does not exit by itself.
