# Verification record

Dated 2026-12-15. This is a record of what the maintainers ran, on the machines listed below, at the time of writing. It is not a guarantee: other machines, OS versions, devices and later commits can behave differently. Anything not listed as PASS was not run.

## Machines

| | |
|---|---|
| Mac | Apple M5 Pro, macOS 27.0.1, Xcode 27.2, Swift 6.4.2, Rust 1.98.1 (and 1.87.0 for the MSRV checks) |
| iOS simulator | iPhone 18 Pro, iOS 27.0 (arm64) |
| Physical device | iPhone 18 Pro, iOS 27.2.1 |

## Summary

| Category | Status |
|---|---|
| Rust tests on macOS with real Metal (`W3D_REQUIRE_GPU=1 cargo test --workspace`) | PASS |
| `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo build --workspace --release` | PASS |
| C header conformance | PASS |
| Cross-compilation checks (Linux `cargo check`; iOS static libraries) | PASS (built or type-checked, not run on Linux) |
| Swift package tests on macOS (`swift test`) | PASS |
| Swift package tests on the iOS simulator (`xcodebuild test`) | PASS |
| Demo app builds (simulator Debug, generic iOS Release) | PASS |
| Demo self-test on the simulator | PASS |
| Background/foreground cycle on the simulator | PASS |
| Demo self-test on the physical device | PASS |
| Background/foreground cycles on the physical device (three) | PASS |
| Lock and unlock on the physical device | PASS |
| Rotation on the physical device | PASS |
| Presentation rate on the physical device | Observed, see below |
| System-generated memory warning | NOT RUN (only the API path was exercised) |
| Real device loss | NOT RUN (only simulated, on macOS) |
| iPad | NOT RUN |
| iOS versions below 27 | NOT RUN |
| x86_64 simulator slice at run time | NOT RUN (built only) |
| Intel Macs | NOT RUN |
| Linux, Windows, Android, Web at run time | NOT RUN |
| GitHub Actions workflow | PASS on the first push, except the advisory check (see below) |
| MSRV 1.87 | PASS: `cargo check` on 1.87.0 for macOS, `x86_64-unknown-linux-gnu`, `aarch64-apple-ios` and the `gltf` feature; tests on 1.87.0 were run before the renderer API change (see below) |

The simulator, device and Swift results in this record predate the renderer API change of the same day (see [CHANGELOG.md](../CHANGELOG.md)). Their re-run is recorded under [Re-run after the API changes](#re-run-after-the-api-changes) when available.

## Evidence

### Rust, macOS (real Metal)

`W3D_REQUIRE_GPU=1 cargo test --workspace`: 448 tests, all passed.

- engine-core: 137 unit tests and 5 doc tests.
- engine-render: 64 unit tests, 39 GPU integration tests in 5 files (`gpu_api` 8, `gpu_custom` 8, `gpu_deferred_uploads` 1, `gpu_lifecycle` 10, `gpu_render` 12) and 1 doc test.
- engine-ios: 175 unit tests and 1 real-Metal lifecycle scenario.
- engine-ffi: 4 unit tests, 5 header-conformance tests and 1 real-Metal end-to-end test through the C ABI.
- examples: 9 unit tests and 7 scene regression tests.

`cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings` and `cargo build --workspace --release` passed.

Header conformance: every function declared in the header has a definition and vice versa; struct layouts, enum values and constants were compared against a C compile of the header; the header compiles as C99 with `-Wall -Wextra -Wpedantic -Werror` and as C++.

### MSRV (Rust 1.87.0)

The workspace declares `rust-version = "1.87"`. It was checked with a Rust 1.87.0 toolchain and the committed `Cargo.lock`, in which `ordered-float` is pinned to 5.4.0 and `image` to 0.25.9 (their newer releases need Rust 1.90 and 1.88 respectively):

- `cargo check --workspace --all-targets --locked` passed for macOS and for `x86_64-unknown-linux-gnu`;
- `cargo check -p engine-examples --features gltf` passed;
- `cargo check -p engine-ffi --target aarch64-apple-ios` passed;
- the full test suite passed on macOS with real Metal on 1.87.0, before the renderer API change (437 tests at that point). After the API change the 1.87.0 runs were `cargo check` only; the 448-test run above used the pinned toolchain (1.98.1).

Nothing was run on 1.87.0 on Linux. The CI workflow has an `msrv` job that runs the workspace check and the `gltf` check with `--locked` on macOS and Ubuntu; it was added after the first workflow run recorded below, and has not run yet.

### Cross-compilation

`cargo check` of the four library crates for `x86_64-unknown-linux-gnu` passed (nothing was run there). The release static library was built for `aarch64-apple-ios`, `aarch64-apple-ios-sim` and `x86_64-apple-ios` at deployment target 15.0.

### Swift package

`swift build` and `swift test` on macOS: 19 tests, 0 failures. `xcodebuild test` on the iOS simulator: 19 tests, 0 failures. The sources compile without warnings with strict concurrency checking (`complete`) and in Swift 6 language mode.

### Demo builds

A simulator Debug build and a generic iOS Release build (`CODE_SIGNING_ALLOWED=NO`) succeeded.

### iOS simulator run

The built-in self-test passed (13 steps): reach running; 120 presented frames; on-demand idle for 2 s with presented and committed-buffer counts unchanged; one scene mutation gives exactly one extra frame; back to continuous; five detach, retired and re-attach cycles; view resize; memory warning through the API; final invariants. In a background/foreground cycle no command buffer was committed after the close, and rendering resumed on the same surface.

### Physical iPhone 18 Pro, iOS 27.2.1 (Debug build)

**Self-test.** The same self-test passed in 9.6 s (13 steps).

**Three background/foreground cycles** (another app in the foreground for about 7 s each, then back). On every `willResignActive`, GPU submission was closed first. `commitsAfterClose` 0, `commitsOutsideSections` 0, `createdAfterClose` 0, `unseen` 0, `forwarded` 0, handler failures 0. No buffer was scheduled or finished after background entry. All GPU work of the closed epoch had completed and the epoch was closed out 4.2 to 6.3 ms after the close call, about 790 ms before `didEnterBackground` arrived. Exactly one already-encoded frame was dropped uncommitted per resign. Rendering resumed on the same surface after the activation settle interval, without re-creating the surface. Totals at the end of that run: 19 964 command buffers committed, 0 errored, 1 device, 0 device losses, 0 surfaces retained.

**Lock and unlock** (side button, 12 s locked). Locking: `willResignActive` (GPU submission closed first; the epoch was closed out 5.5 ms after the close call with all GPU work completed); 1.47 s later a brief `didBecomeActive`; 20 ms later `willResignActive`; 2 ms after that `didEnterBackground`. During the 20 ms activation no command buffer was created or committed (the 50 ms activation settle interval held rendering back). Nothing was scheduled or finished after background entry. `commitsAfterClose` 0, `commitsOutsideSections` 0, `unseen` 0, `forwarded` 0. Unlocking: `willEnterForeground`; `didBecomeActive` 0.8 s later; rendering resumed on the same surface about 50 ms after that; the system resigned the app once more about 150 ms later (one already-encoded frame was dropped uncommitted and submission was closed again); `didBecomeActive` 2.3 s later; rendering resumed on the same surface. No surface was re-created and the halt level stayed none.

**Rotation.** One drawable resize was observed. The surface went from resize-pending to running within 8 ms (one tick) and presentation continued at 120 frames per second afterwards.

**Totals for the lock/rotation session** (about 4.3 minutes, including three app switches, the lock and unlock and the rotation): 182 126 command buffers committed, 0 errored, 26 018 frames presented, 5 frames dropped uncommitted (one per close), 5 epochs closed out, 1 device, 0 device losses, 0 surfaces retained, 0 handler failures.

**Presentation.** In continuous mode in the demo scene (8 draw calls, 79 instances, 9 786 triangles, MSAA 4), presentation ran at 120 frames per second (ProMotion). In on-demand mode an idle scene committed nothing. 7 Metal command buffers were committed per presented frame, the same on macOS and the simulator; all seven are created by wgpu (see [performance.md](performance.md)).

### Re-run after the API changes

Pending.

## Continuous integration

The workflow ran on the first push to `main`. Format, Clippy, tests on macOS and Ubuntu, release builds on macOS and Ubuntu, rustdoc with warnings as errors, the platform-independent checks (Linux and `wasm32-unknown-unknown` for `engine-core`), the iOS device and simulator builds of the static library, and the `cargo-deny` licence, ban and source checks all passed. The separate GPU job passed on the hosted macOS runner with `W3D_REQUIRE_GPU=1`, so the GPU tests ran there on Metal rather than skipping. On Ubuntu the GPU tests skip themselves when the runner has no adapter; whether one was present was not determined, so that job is not evidence of rendering on Linux.

The `cargo-deny` advisory check failed, as expected: `ttf-parser` 0.25.1 is flagged as unmaintained (RUSTSEC-2026-0192). It is a transitive dependency of `winit`, which only the desktop examples use; the engine crates do not depend on it. The check is kept visible and does not block the workflow.

## Known warning

Under `xcodebuild test` on the simulator, Xcode's Thread Performance Checker prints one priority-inversion warning for the render thread while it is idle. The render thread runs at user-interactive quality of service and parks on a semaphore between frames; the checker cannot see which thread will signal a semaphore and reports the wait. The only thread that wakes the render thread is the UI thread, and the UI thread never waits on the render thread, so no inversion exists. The warning is left visible rather than suppressed.

## Not run

- A system-generated memory warning: only the `EngineHost.memoryWarning()` API path was exercised.
- Real device loss: only simulated, on macOS.
- iPad.
- iOS versions below 27, although the binaries target iOS 15.0.
- The x86_64 simulator slice at run time.
- Intel Macs.
- Linux, Windows, Android and Web at run time.
- Tests on Rust 1.87.0 after the renderer API change (only `cargo check` was run on 1.87.0 after it), and Rust 1.87.0 on Linux beyond `cargo check`.
