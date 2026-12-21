# Unreal Engine iOS renderer

The targets use each installed engine’s current build settings and include order. The driver accepts UE 5.7, 5.8 and 5.9 candidates on a Mac with a compatible Xcode, iPhoneOS SDK and Metal compiler. Install and authorize access to Unreal through Epic before attempting a local cook. It reads the shared Unreal iOS packs from the parent benchmark. It runs one scene per Shipping app, with an empty generated level, one camera, and no pawn, HUD, or touch controls. The host driver uses Python 3.9 or later and the standard library.

## Verify, import and package

From the repository root:

```sh
benchmarks/unreal-ios/benchmark generate --output /tmp/mobile-packs

python3 benchmarks/unreal-ios/ue/build.py verify \
  --manifest /tmp/mobile-packs/U03/1x/manifest.json --profile forward --fps 60

python3 benchmarks/unreal-ios/ue/build.py prepare \
  --manifest /tmp/mobile-packs/U03/1x/manifest.json --profile deferred --fps 30 \
  --output /tmp/ue-u03-deferred-30-preflight

python3 benchmarks/unreal-ios/ue/build.py build --engine /path/to/installed-Unreal \
  --manifest /tmp/mobile-packs/U03/1x/manifest.json --profile forward --fps 60 \
  --team "$UE_IOS_TEAM" --output /tmp/ue-u03-forward-60
```

Use a fresh output directory for each invocation. Run `prepare` to inspect profile-specific config, source hashes and copied W3DB inputs without UE. Use separate projects for each renderer and cadence and run their builds serially. The installed Unreal tools share an AutomationTool mutex. Supply `--team` for a locally provisioned development IPA and `--bundle-prefix` when an existing profile requires a different app identifier. The standard device harness expects the default prefix and separate IDs ending in `.forward.fps60`, `.deferred.fps60`, `.forward.fps30` or `.deferred.fps30`. Omitting the team produces a locally packaged unsigned app.

The driver compiles the editor module, imports the assets, cooks iOS Shipping content to the local filesystem and assembles the app with Xcode. The package step uses existing local provisioning and keeps provisioning updates disabled. A signed build checks the iPhoneOS arm64 executable, bundle identifier, local signature and team, Unreal content containers, and staged benchmark input before writing the IPA hash. Project staging, exact engine and toolchain versions, package logs and build evidence are retained in the output directory. The command ends after local packaging. [Epic cooking and packaging](https://dev.epicgames.com/documentation/en-us/unreal-engine/build-operations-cooking-packaging-deploying-and-running-projects-in-unreal-engine)

The importer creates the level and cooks Unreal static meshes, materials, and textures from the verified pack. W3DB instance transforms and tints remain resident and are loaded before warm-up. Instanced LOD uses one mesh per group and measures distance at the group origin, matching the Rust node policy. The scene uses native Unreal unlit, masked, translucent and Default Lit materials as appropriate. The Lambert fixtures use Default Lit with zero material specular and an ambient emissive term. The adapter converts intensity for all-Lambert packs to account for the diffuse BRDF's 1/π factor. Local lights use the encoded sRGB colour bytes, candela, inverse-square falloff and range in centimetres. Near-field attenuation, material evaluation, shadow filtering and blend ordering can still differ from Rust. The app requests the reference background clear via the scene view. Always check the actual shipped output at the supplied checkpoint poses.

For the [aligned iOS packs](../README.md#aligned-ios-checkpoint-packs), point `--manifest` at the selected 1208 × 2624 pack. Both profiles request that full viewport directly. The IFC importer preserves the shared W3DB vertex and index order and checks imported and cooked mesh counts. The IFC presentation path fills unoccupied far-depth samples with the authored background in the mobile pass and neutralizes selected display transforms. Keep the resolved output PNG without post-capture changes.

## Profile and run evidence

| Profile | Renderer | AA request | Cadences | Viewport from pack |
| --- | --- | --- | --- | --- |
| `forward` | Metal Mobile Forward | 4× MSAA | 60 and 30 Hz | 1206 × 2622 native or 1208 × 2624 aligned |
| `deferred` | Metal Mobile Deferred | One sample, post AA off | 60 and 30 Hz | 1206 × 2622 native or 1208 × 2624 aligned |

Both variants request a 100% render scale with dynamic resolution disabled, an HDR-linear mobile intermediate and SDR output. UE requires Mobile HDR for Mobile Deferred. Postprocessing policy disables filmic tone curve, bloom, automatic exposure and motion blur. The app checks Metal Mobile feature level, cooked path, AA configuration, view/viewport size and the engine's requested frame pace. UE's frame pacer exposes its configured cadence. Measure displayed cadence from a physical-phone trace. [Epic mobile shading paths](https://dev.epicgames.com/documentation/en-us/unreal-engine/mobile-rendering-and-shading-modes-for-unreal-engine), [Epic frame pacing](https://dev.epicgames.com/documentation/en-us/unreal-engine/frame-pacing-for-mobile-devices-in-unreal-engine)

On a separately authorized physical run, collect the `org.wgpu3d.mobilebench` signpost in Instruments. The `benchmark/render_measurement` interval begins after warm-up at camera time zero. U10 uses the pack's 600-second window. The UUID in the signpost binds it to the app's session directory under `Documents/UnrealMobileBench/` in the app container. `session.json` reports configuration, counts and run status. `game-ticks.csv` reports game-thread tick intervals as diagnostic data. With the [opt-in footprint protocol](../README.md#sample-process-footprint), the harness adds `-BenchFootprintV1` for physical replay and verifies the `process_footprint` samples in `session.json`. Use a fresh image gate for the signed build. A deactivation or background transition ends the interval as interrupted.

Use `--checkpoint CP01` at build time or pass `-BenchCheckpoint=CP01` at launch to select capture-only mode. Substitute each checkpoint ID declared in the selected manifest. This applies the explicit pose, waits for warm-up and saves `viewport.png` and `session.json` without opening a measured interval. Retain the unedited viewport PNG and the corresponding scene manifest, IPA identity and trace. Pair each UE profile with a Rust run using the same AA and cadence. The viewport record and CVars are supplemental. Obtain platform/renderer trace evidence for actual drawable and scene attachment extent, effective sample count, pixel/output format, executed passes, presented frames and lighting. The app checks the configured forward light grid budget, including for translucent materials under Mobile Deferred, and counts placed lights. Opaque Mobile Deferred uses its standard local-light pass. U06 qualifies only after confirming that UE actually shades the required lights.

The phase uses resident assets. U09 demonstrates a camera cut, with the preceding pose held until the cut. Use a separate streaming workload and evidence to measure residency changes.

For an approved aligned U03/1x Forward 4× geometry-v2 checkpoint, the harness supplies `-BenchGeometryMaskV2` with the selected `-BenchCheckpoint=CP01` (substitute each checkpoint ID). The app records independent original, black, white and restored viewport captures and their frame evidence. Retain all roles for the [offline geometry verifier](../README.md#repeat-an-offline-geometry-verification). This mode only produces image evidence.

## Verification status

The local build validation uses installed UE 5.9.0-61469031 with Xcode 27.2 and iPhoneOS SDK 27.2. Offline tests exercise shared manifest and payload integrity, both profiles and cadences, and app archive verification. The [device checkpoint results](../README.md#device-checkpoint-results) include a repeat of six passing pairs of resident IFC geometry with unlit colour and a passing Forward 4× U03/1x lit CP01 after the Unreal recook. The repeat checks the two cooks' full-size image outputs. The earlier failed U03 pair remains part of the record. Separately cooked 30 Hz IFC archives were packaged unsigned offline. No paired performance or energy result has qualified.
