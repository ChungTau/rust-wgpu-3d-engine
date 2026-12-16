# Phase 0 Limitations, Missing Observability, and Review Findings Impact

## 0. Existing Results Fail Visual Equivalence

**No cross-engine number recorded so far may be cited.** The checkpoint screenshots of the first measurement campaign fail the image-equivalence gate (METHODOLOGY.md section 3), and that must be investigated and the screenshots retaken before any headline number exists.

- **B0 vs U0** (`benchmark validate-images --baseline B0` over the B0 UI-test captures and the U0 in-app captures): 1 of 16 checkpoint pairs pass. S02: 0 of 4 (worst tile SSIM 0.16). S09: 1 of 12 (worst tile SSIM of the failing pairs 0.71 to 0.92). Global SSIM is 0.988 to 0.998 everywhere and coverage deltas are small, so the failures are local.
- **B1**: there are no Rust B1 checkpoint captures. The B1 result bundle in the first campaign's output is incomplete (no `Info.plist`; `xcresulttool` cannot read it), so the B1 gate is `MISSING` and every B1 comparison is `INVALID`.
- The `compare-*.json` files of the first campaign predate the gate (they say `PASS`); re-run `benchmark compare`. Its earlier `visual-equivalence.json` uses the old `{"pairs": [...]}` format, which the gate rejects.
- Even a passing gate could not unlock those runs: their build records predate build binding (the Rust build summary of that campaign has no full SHA or XCFramework provenance, the Unity records no `build_id`), so a gate made over them is unbound and every comparison stays `INVALID`. Re-measure with builds made by this version of the suite.

**Likely cause (from the data, not yet proven).** Every failing pair fails on the bottom-right tile, where most of the strongly differing pixels sit at the right edge (x ≥ 1120 px of 1206, mostly y ≈ 1930–2390 px of 2622). The Rust captures there show an iOS system edge tab (a rounded dark tab with a `<` chevron) and its soft shadow; the Unity captures do not. The Rust images come from `XCUIScreen.main.screenshot()`, which captures the whole screen including system overlays, while Unity reads its own back buffer (`ReadPixels`), so the two capture methods do not see the same thing. With the right 86 px band masked out, all 12 S09 pairs pass (worst tile SSIM 0.98); S02's flat background still fails in that tile (0.77, or 0.93 with a 226 px band) because the overlay's soft shadow darkens the flat background further left. Left of that band the images are close but not identical: 0 to 0.4% of pixels differ by more than 24 of 255 in a channel (mean absolute difference 0.2 to 1.4), along geometry edges in S09, which fits antialiasing or a slightly different animation time rather than different shading. None of this is verified until the screenshots are retaken with the same capture method on both engines (in-app capture of the drawable on the Rust side, or with the overlay dismissed) and the gate passes. (Those captures were aligned to checkpoints by sleeping; the UI test now waits for the app's checkpoint signal, METHODOLOGY.md section 3.)

**Rust captures are now taken in the app.** `benchmark capture-checkpoints` reads back the frame the engine rendered (METHODOLOGY.md section 3), as Unity reads its back buffer, so no system overlay can be in either image; the UI-test screenshots remain only as a fallback (`--method xcuitest`), and the gate refuses to compare captures of different kinds. Every gate made so far (schema 3.1, UI-test screenshots, including the B1 and B2 gates that passed after a retry) is read as a screen capture and no longer unlocks a comparison: re-capture on the device and re-run `validate-images` before citing anything. The in-app path has been run in the iOS Simulator only (all 17 gated checkpoints, S07 16 included); on a device it is unverified until that re-capture. Residual risks: the app clears `CAMetalLayer.framebufferOnly` on the engine view in this mode only (wgpu configures the drawable framebuffer-only, and a blit needs it readable), which could change how the compositor treats the layer; and completion is inferred from the host's counters (two later frames presented, then every committed command buffer completed, none errored), not from a completion handler, which native hooks may not install.

**S07 workload parity.** URP Forward shades at most 8 local lights per object, so the S07 runs with 16 and 64 lights made Unity shade fewer lights than the engine (`out/unity-ios-phase0/s07-investigation.md`); those Rust-versus-Unity S07 numbers are not comparable. S07 16 and 64 now run on a Unity Forward+ app (`unity_renderer` in the suite spec), `compare` refuses Unity runs of another renderer, and S07 16 has an image gate (1 checkpoint). S07 has not been re-measured on Forward+ yet.

Other gaps of the first campaign's records:

- **Memory**: their Rust `peak_resident_mb` was `getrusage().ru_maxrss` (peak RSS) while Unity's was `phys_footprint`. The loader now reads the Rust values as `peak_rss_mb`, which is never compared; Rust footprints must be re-measured.
- **Pairing**: the runs carry no `trial.pair_id`, so `compare` finds no pairs and reports `INVALID` until trials are re-run with `benchmark run-pairs`.
- **CPU time**: no record has `cpu_process_time_per_frame_ms`; the Time Profiler traces exist and `parse_xctrace.py` can now derive it.
- **Startup**: Rust measured from its first Swift global (`DispatchTime` uptime), Unity from `Time.realtimeSinceStartup`; neither counted the time before `main`, and they ended at different points (Rust polled for the first present every 20 ms, Unity took the end of the first frame), so those startup numbers are not comparable across engines. Their records have no `startup_clock`, and `compare --kind startup` refuses them; re-measure.
- **Rust checkpoint captures** came from a separate Debug UI-test build, not the measured Release app; a gate over them (schema 3.0.x) is rejected. Retake them with `benchmark capture-checkpoints`.
- **Launch failures**: about 90 trials failed with a transient `devicectl` launch error (CoreDeviceError 10002 / POSIX 22) that was not retried, and `startup`/`idle` still exited 0 (REPRODUCIBILITY.md, "Exit Codes and Launch Failures").
- **Idle traces**: `idle --metal-trace` recorded no trace for Rust; it now does, for the whole idle suite.
- **Provenance**: the records have no `build` block (full SHA, dirtiness, XCFramework profile, LTO check) and no `render_features` report.

## 1. Environment & Execution Blockers

1. **Machine state is not recorded here.** Whether Unity `6000.7.0f1` and a device are available is a fact of one machine at one time: `benchmark doctor` writes it to `out/unity-ios-phase0/environment/doctor.json`, and `benchmark report` lists its blockers. The first campaign built U0 and measured both engines on a single device model (see each run record's `device`).
2. **One device model.** Results are per device; no cross-device conclusions.
3. **Whole-Device Energy (`Power Profiler`)**: Requires disconnecting wired USB and MagSafe charging (system energy reports zero while charging) and running paired 30-minute sessions for both engines. Marked `BLOCKED` / `NOT_MEASURED` in Phase 0.
4. **30-Minute Sustained Thermal Capacity Runs**: Phase 0 pilot runs establish single-trial and multi-trial short windows; full 30-minute sustained AB/BA capacity sweeps are deferred.
5. **Unity checkpoint capture identity**: the Unity screenshots are taken by the measured app itself (`--mode checkpoints`, back-buffer `ReadPixels`) and the gate binds the Unity build of each renderer variant, but no capture record ties the screenshot files to that run the way `capture.json` does for Rust. S07 has a single checkpoint (the scene manifest defines one), so its gate rests on one image.
6. **Startup end point**: both engines end `startup_first_presented_ms` at the submission of the first frame (render-thread present call), not when the compositor shows it (`MTLDrawable.presentedTime`); the display latency after it is not measured on either side.
7. **SoC** is recorded as `unknown`: neither `devicectl` nor the app reports it. The Rust app records the Metal device name and the highest Apple GPU family it supports; the Unity app does not yet.
8. **Stale-install detection** relies on the suite's own install record (`builds/device-installs.json`), because `devicectl` cannot report which build an installed app is. An install of one of the suite's bundle ids made outside the suite (Xcode, another clone) after the suite recorded its own is not detected; if the UI tests then time out "while enabling automation mode", uninstall `com.wgpu3d.bench.phase0.rust.uitests.xctrunner` by hand.

## 2. The 16 Technical Review Findings (reviewed at `B0`)

All 16 are remediated on `main` (`CHANGELOG.md`, Unreleased: "Technical review remediation", "Restricted extension API and requested-versus-effective render features"; `docs/verification.md`, "Technical review remediation"). `B1` includes the fixes.

| ID | Finding | Impact on Phase 0 Benchmarks (`B0`) | Status on `main` (`B1`) | Benchmark Handling |
|---|---|---|---|---|
| **H1** | Rust extensions can bypass admission gate (`Device::queue`) | None on consumer benchmark (public Swift/C API only) | Remediated: restricted extension API by default; raw wgpu only through `unsafe` trusted tier | None needed |
| **H2** | Incomplete Metal observation can close out epoch | Latent risk under background/resign stress | Remediated: incomplete ledger halts the host (`Halt::Retained`) | Avoid background interruptions during scored windows; a halt fails the run |
| **H3** | Undersized shader binding halts host | None (built-in Unlit/Lambert materials only) | Remediated: only the material is skipped and reported | Manifest payloads validated before upload |
| **H4** | Default `strip -S` breaks C/C++ linking on Xcode 27.2 | Blocked the default Release link of `B0` | Remediated: archives unstripped by default, `--strip` opt-in behind the link matrix | `B0` was built with `--no-strip`; no workaround on `B1` |
| **H5** | Upload completion inferred from next queue | Corruption risk if a frame is dropped mid-upload | Remediated: uploads complete explicitly (flushed, deferred or discarded) | A timed window with `framesDropped` growth is `PROVISIONAL` |
| **M1** | Swift teardown detach reentry | Affects view dismantle/reattach churn | Remediated | Single persistent `EngineView` per launch |
| **M2** | Editing unattached engine submits work on idle view | Invalidates multi-engine on-demand zero-submission | Remediated; device idle runs: `m2_regression_observed` true on `B0`, false on `B1` (also false in a Simulator run) | `benchmark idle` probes it (`idle_multi_engine_m2`) |
| **M3** | LOD hysteresis crosses scene boundaries | Only if scenes are swapped on one `Engine` | Remediated | Fresh `Engine` per process launch |
| **M4** | Depth-only material alters color with depth prepass | Only for depth-only occluders with prepass/occlusion culling | Remediated | No depth-only materials in the MVB scenes |
| **M5** | Unbounded queued scene command memory when painter cannot drain | Risk during S04 dynamic updates | Remediated: scene commands of hidden/detached views applied every pass, queue limit | Dropped frames make a run `PROVISIONAL`; footprint recorded |
| **M6** | Native pass loan lifetime/exclusivity | None (no `NativeMetalHooks`) | Remediated | N/A |
| **M7** | Swift trivial storage padding initialization | None on `StandardVertex` / `Instance` (no tail padding) | Remediated (`PackedBytes`, zeroed padding) | `StandardVertex` packed explicitly at 48-byte stride |
| **L1** | Rust resource handles are scene-local | None (single scene per `Engine`) | Remediated (`SceneError::ForeignHandle`) | N/A |
| **L2** | CPU-only recovery docs mismatch (`RawBindGroup`) | None | Remediated (documentation) | N/A |
| **L3** | Experimental capability reporting ambiguity | A requested feature could be silently ignored | Remediated: `w3d_library_capabilities`, `w3d_engine_effective_render_features` | The Rust app records requested vs effective features and fails the run if a requested one is not in effect |
| **L4** | Passthrough MSL safety contract | None (no custom MSL shaders) | Remediated | N/A |

## 3. Missing Public Engine Observability APIs (Recommended for Future Phase)

Because `benchmarks/unity-ios/` treats `WGPU3DEngine` as an unmodified consumer dependency, the following could not be queried through the public Swift/`w3d_*` APIs on `main` and are measured externally or flagged as unavailable:

1. **Per-frame `encode_time` & `submit_time`**: `RenderStats` in `engine-render` has them, but neither `W3DEngineStats`/`W3DRenderStats` nor Swift's `EngineStats`/`RenderStats` exposes them. CPU cost is therefore taken from Instruments `Time Profiler`.
2. **GPU Main-Pass Timestamps (`gpu_main_pass_time`)**: the Apple host does not request `TIMESTAMP_QUERY` (`docs/verification.md`), so GPU busy time comes from `Metal System Trace`.
3. **Compositor presentation time**: `HostStatus.lastPresentNanoseconds` records when `present` was called on the render thread, not `MTLDrawable.presentedTime`; frame intervals are display-link tick intervals (METHODOLOGY.md section 4).
4. **PBR, shadows, tone mapping and bloom through the C ABI**: materials are `UNLIT`, `LIT` or `CUSTOM`; local lights cast no shadows through the C ABI; `W3DRenderFeatureReport` reports `bloom` and `tone_mapping`, but no C function sets them yet. This still blocks `S10` cross-engine parity through `WGPU3DEngine`.
