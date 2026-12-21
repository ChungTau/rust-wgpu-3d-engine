# Rust iOS runner for the Unreal benchmark

The runner uses the root Swift package and its Rust wgpu/Metal XCFramework. It links the existing Swift W3DB decoder, scene builder, drawable readback, and process-footprint sampler from the Unity benchmark. It evaluates the Unreal workload contract with linear camera interpolation and explicit holds and cuts. The shared loader verifies every payload hash before handing it to the engine.

## Offline build and simulator check

Use the repository-pinned Rust toolchain, Xcode and an existing XcodeGen installation. Build the shipping-profile XCFramework locally if one is absent. From the repository root:

```sh
export CARGO_TARGET_DIR="$PWD/target"
export CARGO_NET_OFFLINE=true
tools/build/build-xcframework.sh --release
benchmarks/unreal-ios/benchmark generate
benchmarks/unreal-ios/rust/build.py preflight
benchmarks/unreal-ios/rust/build.py simulator
# Set SIMULATOR_UDID to the ID of the selected booted simulator.
benchmarks/unreal-ios/rust/smoke.py --simulator "$SIMULATOR_UDID"
```

Preflight checks the XCFramework source stamp and every architecture's embedded fingerprint, then validates the offline pack. The build bundles only the validated pack manifest, index and payloads. Any separate fixture worktree can be selected with global `--benchmark <path-to-benchmark>` and `--packs <path-to-pack-root>` options before the build subcommand. The Swift package resolves locally and the simulator app builds for the Mac's architecture in Release without code signing. It is separate from the Unity runner and uses bundle ID `com.wgpu3d.bench.unreal.rust`.

Simulator smoke installs only this benchmark bundle on the explicitly selected booted simulator. It exercises all 15 pack entries, checks all three instance and light counts and the city flight and cut, checks U05 directional cutout shadows and U08 typed PBR registration using paired simulator image controls, and tests that the U07 drawable PNG contains rendered content. It also validates refusal of unsupported materials and malformed descriptors. It saves reports and the PNG under `out/unreal-ios/rust/smoke/`. These are functional checks. Simulator timing, dimensions and sample counters cannot qualify the physical-device comparison.

## Device workload and checkpoint modes

The archive build uses `benchmarks/unreal-ios/rust/build.py archive --team <local-signing-team>`. This command archives locally and does not deploy. Use the approved signing process when the operator has authorization for a physical-device session.

Pass launch arguments through the approved deployment or trace tooling. For example:

```text
--scene U03 --density 1x --profile forward --target-fps 60 --mode replay --run-id run-unique-a
--scene U03 --density 1x --profile forward --target-fps 60 --mode checkpoints --run-id captures-unique-a
```

Use `forward` for the 4× MSAA comparison and `deferred` for the single-sample comparison. These select the reference protocol's AA and quality settings. The Rust renderer uses wgpu/Metal for both. The app requests an exact 30 or 60 FPS display-link range and verifies the encoded frame's effective samples, features, lights and output size. The default pack renders at 1206 × 2622. For a separate aligned IFC or U03 comparison, build with `--packs <path-to-aligned-pack-root>` before the subcommand. The pack requires a full 1208 × 2624 drawable rendered directly. The IFC launch uses `--scene U03 --density ifc_v1`. Device attachment extent, compositor presentation timing and sample counts must still be verified from the controlled trace.

The replay app starts with the selected pack's untimed warmup, resets the camera clock, then runs the timed replay using actual display-link timestamps. The first callback after warmup anchors measurement. A callback at or beyond the end closes measurement and is excluded. A boundary more than 50 ms late invalidates the replay. It emits `W3D Replay Warmup` and `W3D Replay Measure` signposts under `com.wgpu3d.bench.unreal.rust`. Checkpoint mode sets the exact fixture camera, waits for the pose to render, reads back the resolved drawable after GPU completion and emits a `W3D Checkpoint` interval per image. Copy the run's `Documents/unreal-ios/<run-id>/` directory to retain the app record and any checkpoint PNGs. Run IDs must be unique because the app preserves an existing report directory.

The app record identifies the scene manifest and camera replay by SHA-256, records the observed drawable and engine sample counts, and gives host present-call and display-link counts. With the [opt-in footprint protocol](../README.md#sample-process-footprint), the harness passes `--footprint task-vm-v1` for a physical replay. Inspect `process_footprint` in its original `report.json`. Legacy samples in the app report do not establish the new protocol's coverage. The app marks device runs as pending trace and does not issue performance or battery verdicts. Use the distinct trace and image sources in the [benchmark evidence contract](../README.md). CPU/GPU work attribution and compositor presentation cadence are derived in Instruments. The app's host present-call counts are diagnostic.

For the approved aligned lit U03/1x geometry-v2 collection, the harness passes `--coverage geometry-v2` in checkpoint mode. It reads the original, black, white and restored drawable from distinct completed frames. Keep the original reports and PNGs for [offline geometry verification](../README.md#repeat-an-offline-geometry-verification).

On the iOS Simulator with an IFC pack, append `--ifc-mesh-layout standard` or `--ifc-mesh-layout static-unlit` to a U03/ifc_v1 60 Hz checkpoint launch. Run both variants with distinct run IDs in each supported AA profile. The report records format, submitted geometry bytes and fallback reasons. Replay and footprint sampling are outside this switch. The [retained physical iPhone measurement](../README.md#retained-ifc-footprint-measurements) used a separately built local adapter to exercise the shipped API.

## Archive a signed install for evidence

When the device harness installed a signed Rust app directly from an XCArchive, create an evidence IPA locally once the original install receipt exists. Set `SIGNED_XCARCHIVE_APP` to that exact app under `Products/Applications`, `SESSION` to its recorded device session, and `PACK_ROOT` to the original pack. For IFC set `W3D_IFC_ROOT` to the pinned source checkout.

```sh
python3 -B benchmarks/unreal-ios/rust/archive_evidence.py \
  --app "$SIGNED_XCARCHIVE_APP" --installed "$SESSION/installs/rust/installed.json" \
  --packs "$PACK_ROOT" --density ifc_v1 --fps 60 --output "$NEW_IPA"
```

Choose a new .ipa path and corresponding .ipa.json sidecar in an existing directory outside the inputs. The archiver verifies the local signed bundle and pack against the install receipt and preserves the files and file modes. The resulting IPA is a later evidence copy. The install receipt still describes the original .app. Retain both privately because the copy includes the embedded development provisioning profile.

## Capability limits

U05 uses a typed alpha mask and directional shadows. U08 uses typed PBR parameters and a shared 2K sRGB base texture. The simulator smoke compares U05 with shadows disabled and U08 with uniform material factors to verify visible effects. Unsupported requirements and malformed assets are refused before measurement. Checkpoint capture requires native Metal hooks in the XCFramework.

Device comparisons require the image gate for the exact packaged workload and settings. U09 keeps its city resident during the teleport. U10 replays the pack for 600 seconds after 30 seconds of warmup. A simulator smoke window simply verifies that the chosen scene renders and updates.
