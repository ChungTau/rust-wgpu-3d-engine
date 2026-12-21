# Unreal Engine mobile renderer comparison on iPhone 18 Pro

This benchmark generates shared workload packs and analyzes paired iPhone captures offline. The comparison is between Rust Release using wgpu/Metal and Unreal Shipping using one of the mobile forward or deferred renderers. Run each renderer and frame target as a separate comparison. The primary target is 60 FPS, with 30 FPS as a separate target. The [checkpoint results](#device-checkpoint-results) cover resident IFC geometry with unlit colour and one lit U03/1x Forward checkpoint. Keep build-specific evidence with each comparison.

## Generate and verify the workload packs

From the repository root, using Python 3.11 or later (verified with 3.14.6):

```sh
benchmarks/unreal-ios/benchmark generate
benchmarks/unreal-ios/benchmark validate
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s benchmarks/unreal-ios/tests -v
```

The default pack root is `out/unreal-ios/packs`. Override it with `generate --output <directory>` and `--packs <directory>` on the other commands. Use the same validated pack for both builds. Validation replays the offline generator for the requested workload and checks the manifest and payload hashes. Keep the original pack and binaries with every retained comparison.

| Workload | Density | Fixture |
|---|---|---|
| U01 | `default` | Initialized renderer and a clear drawable |
| U02 | `1000`, `10000`, `100000` | Tinted instanced boxes replayed along the same camera path |
| U03 | `1x`, `dense` | The shared S09 city block, plus a separate larger district with over 2,500 seeded buildings |
| U04 | `default` | Furnished, locally lit room and a walk through its doorway to an exterior courtyard |
| U05 | `default` | Sunlit park with instanced crossed leaf cards, cutout texture, and directional shadow requirement |
| U06 | `16`, `64`, `256` | Ranged point lights illuminating geometry across the scene |
| U07 | `moderate` | Eight ordered alpha layers in front of a backdrop. A controlled glass overdraw proxy |
| U08 | `default` | Textured PBR material grid with 2K base color and varied metallic and roughness |
| U09 | `1x` | Resident city flight and camera teleport at 22 seconds. Streaming measurements require separate evidence of real asset residency changes |
| U10 | `1x` | 600 seconds of continuous city replay, following a 30-second warmup |

A pack lives at `<root>/<Uxx>/<density>/manifest.json`. Binary assets use the existing [W3DB v1 format](../unity-ios/shared/binary_format.md). Positions are right-handed meters with +Y up and −Z forward, matrices are column-major, and material colors are linear except the inherited sRGB-encoded local light colors. UVs and pixel rows start at the top. Mesh, texture and instance payloads are ready before the timed window.

The base manifest follows the shared scene field shapes. `unreal_ios` extends them with `suite`, `required_features`, `local_light_count`, `camera_policy`, `camera_cuts_s`, `msaa_by_profile`, `warmup_s` and `minimum_checkpoint_foreground`. The foliage material uses `blend: "mask"`, `alpha_cutoff: 0.5`, and `lighting.directional.casts_shadows: true`. PBR materials use `shader_model: "pbr"` with scalar `metallic` and `roughness`. Adapters must surface unsupported requirements, including when engine platform limits prevent all listed lights or render features from taking effect.

Replay policy `linear_hold_before_cut_v1` uses `camera_path` and its duration with linear interpolation of eye, target, and up. The replay digest includes the policy, cut times, path, and checkpoint poses. For a keyframe whose time appears in `camera_cuts_s`, hold the preceding pose for the incoming segment, then jump to the cut pose at that time. For U09 at 3 seconds, one quarter through the opening segment, the eye is `[0, 3.1, 34.5]` and the target is `[0, 3.75, -4.5]`. The eye holds `[15, 14, 32]` at 20 seconds and jumps to `[-21, 18, -28]` at 22 seconds. U10 repeats the 60-second path. The explicitly listed checkpoint pose supplies the camera for each PNG, including when its nominal timestamp falls between replay poses.

## Aligned iOS checkpoint packs

The native Rust packs render directly at 1206 × 2622. The default generator still produces all 15 original pack entries. Use the alignment option to create a separate U03/1x control and, if you have the pinned local source, a separate Central IFC pack.

```sh
benchmarks/unreal-ios/benchmark generate --align-ios4 --output out/unreal-ios/control-aligned
benchmarks/unreal-ios/benchmark validate --packs out/unreal-ios/control-aligned

# Set W3D_IFC_ROOT to the checkout containing the pinned local city source.
benchmarks/unreal-ios/benchmark generate-ifc --city-root "$W3D_IFC_ROOT" \
  --output out/unreal-ios/ifc-packs
benchmarks/unreal-ios/benchmark generate-ifc --city-root "$W3D_IFC_ROOT" \
  --align-ios4 --output out/unreal-ios/ifc-aligned
benchmarks/unreal-ios/benchmark validate --packs out/unreal-ios/ifc-aligned
```

The IFC converter verifies the local origin and geometry against pinned source digests. Source assets and generated images stay local. The aligned packs are indexed as `u03_ios4_v1` and `ifc_ios4_v1` with the original workload densities `1x` and `ifc_v1`. The corresponding manifest paths remain `U03/1x/manifest.json` and `U03/ifc_v1/manifest.json` under the respective pack roots.

The aligned pack uses complete 1208 × 2624 images that both engines render directly, at scale 1. On this iPhone the aligned Rust drawable is centred and two pixels wider and taller than the native 1206 × 2622 panel. Retain the separate native Rust output. Keep every pixel of the full aligned PNG without cropping, scaling or offline colour changes. Render both matched AA profiles from [the Rust build](rust/README.md) and [the Unreal build](ue/README.md) using the selected pack.

## Device checkpoint results

The lit U03/1x Forward CP01 pair passed on an iPhone 18 Pro running iOS 27.2.1 after the Unreal recook. Both apps rendered directly at 1208 × 2624 with 4× MSAA. Full-image SSIM was 0.996468, minimum tile SSIM was 0.996392, and the foreground coverage difference was 0.0539 percentage points. The Rust PNG matched the earlier failed pairing byte for byte. Only CP01 was captured for this updated lit pair.

In the same session, Rust Release and UE 5.9 iOS Shipping repeated all six Central IFC image pairs at 1208 × 2624. Three poses passed with UE Mobile Forward 4× paired with Rust forward 4×, and three with UE Mobile Deferred 1× paired with Rust forward 1×. These poses show the resident district with unlit colour. Full-image SSIM was 0.994163–0.996421, minimum tile SSIM across the pairs was 0.993387, and the largest foreground difference was 0.0014 percentage points. Eleven of the twelve full-size PNGs matched the earlier IFC session byte for byte. UE Mobile Deferred CP01 changed and still passed, with full-image SSIM 0.994340 and minimum tile SSIM 0.996125.

The earlier lit U03/1x Forward CP01 pair failed even after matching the background. Full-image SSIM was 0.949955, minimum tile SSIM was 0.769062, and foreground coverage differed by 23.484 percentage points. The passing recook covers the stated lit pose only. Other lit poses, glass, material detail and streaming quality need independent checks. The seven passing pairs are bound to their original signed executables and receipts. They predate the opt-in footprint apps, which require their own image gate. The signed session covered image captures. Earlier diagnostic IFC replays lacked matched Instruments traces, and the single-sample Rust run overshot its window. Sustained frame timing and energy remain unmeasured.

### Full lit U03/1x gate history

All sessions used the aligned Forward 4× workload, with their own signed builds and receipts. The full v1 run passed native viewport SSIM at all 12 poses. It failed overall at CP05 and CP06, where the old background-colour threshold classified very similar dark window pixels differently. The foreground differences were 31.1556 and 6.3635 percentage points respectively. The passing CP01 recook remains a single-pose result.

The separate geometry-v2 run captured 96 ordered viewport, black, white and restored PNGs across both engines and all 12 poses. Native RGB passed the 0.99 full-frame and 0.95 minimum-tile SSIM thresholds at every pose. Coverage still failed overall because the Unreal CP01 calibration could not validate its background response. That invalidates coverage verification at the other Unreal poses. The capture does not establish actual attachment sample coverage or the cause of the response difference.

The offline endpoint analysis (A1) reuses the geometry-v2 controls and retains every unproven pixel as 0–100% covered. It requires each engine to have at least 2% proven coverage and the worst-case gap to be at most five percentage points. Under the primary model and ±4 code tolerance, CP04 and CP10 passed conditionally, ten poses were unavailable and none was proved outside tolerance. CP10's worst-case gap was 3.715 percentage points, rising to 7.975 under ±8 stress. CP05's 62.405-point upper bound is uncertainty. The overall A1 result is unavailable. These controls preserve the original v1 and v2 failures and carry no replay eligibility.

### Repeat an offline geometry verification

For the aligned U03/1x pack, the approved checkpoint workflow accepts `checkpoint --profile forward --engine <engine> --checkpoint <checkpoint> --geometry-mask-v2`. Retain every role, the signed build, pack and local receipts for all twelve checkpoints per engine. Use the source version pinned by the original session when verifying its saved geometry-v2 gate.

```sh
python3 -B benchmarks/unreal-ios/device.py --packs "$PACK_ROOT" \
  --density 1x --fps 60 --out "$SESSION" gate-v2 \
  --profile forward --checkpoint all --verify-pin
```

For the separate A1 archive, retain the independently pinned design, original geometry-v2 verifier checkout and the expected result digest. The endpoint tool checks the canonical private archive and does not collect new images. Exit code 2 can report an unavailable or failed gate with intact evidence.

```sh
python3 -B benchmarks/unreal-ios/endpoint_gate.py \
  --session "$SESSION" --packs "$PACK_ROOT" --v2-source "$V2_SOURCE" \
  --design "$FROZEN_DESIGN" --output "$A1_RESULT" \
  --verify --expected-sha256 "$A1_RESULT_SHA256"
```

## Record and compare

Before any device operation, obtain authorization for the specific iPhone and record the approved start and deadline. The device harness requires an explicit UDID and an unexpired UTC window of at most 45 minutes. Use a fresh output directory for each pack and target rate. The harness expects `com.wgpu3d.bench.unreal.rust` and `org.wgpu3d.mobilebench.<profile>.fps<rate>`. Complete builds and signing locally before the window.

Use one physical iPhone 18 Pro and fixed OS, display brightness, 60 Hz display refresh, portrait posture, background activity, and network state. Run on battery power with Low Power Mode disabled. Match the reported thermal condition across trials. Launch a fresh process for every run and alternate A/B then B/A, with A as Unreal and B as Rust. Three independent pairs provide a provisional result. U10 needs one pair per approved device session with enough time for the two 630-second warmup and measurement windows and the device to settle between them. Ten independent pairs are the minimum for parity or improvement.

Use the exact portrait drawable and internal render extent declared in the pack (1206 × 2622 native or 1208 × 2624 aligned), scale 1, SDR sRGB output, fixed scene feature quality, disabled tone mapping, and disabled dynamic resolution, upscaling and frame generation. Use realized 4× MSAA on mobile forward and 1× samples with AA disabled on mobile deferred. Both Unreal profiles request the Mobile HDR intermediate. The Rust wgpu profile uses the SDR intermediate. Record where those settings were observed in the retained device evidence and verify output equivalence at every checkpoint. A build-time CVar, requested view size, fallback path, or app-only counter is insufficient evidence that the equivalent device workload ran.

Use [`device.py`](device.py) with `--packs`, `--density`, `--fps` and `--out` before the subcommand. Its offline `preflight` checks a signed app and its pack/build receipts. In the approved device window, `install` and `checkpoint` verify the installed settings, scene counts, raw image dimensions and image digests. Then verify all retained checkpoint receipts offline.

```sh
python3 -B benchmarks/unreal-ios/device.py --packs out/unreal-ios/ifc-aligned \
  --density ifc_v1 --fps 60 --out out/unreal-ios/ifc-session gate \
  --profile forward --checkpoint all
```

Repeat for `--profile deferred`. Replay requires a passing full gate tied to the matching executables, pack, profile, cadence and session receipts. Collect fresh image evidence after a relevant build or settings change. The optional adopted-Rust path verifies retained baseline inputs and requires `--require-exact-ifc` on both UE installs for aligned IFC.

Capture the resolved drawable before UI overlays in lossless 8-bit PNG at every checkpoint in both apps using the measured build and settings. Sample the measured replay separately using Instruments, keeping each raw trace and the normalized export. Record GPU execution occupied by the process per frame, CPU work attributed to the process per frame, compositor presentation intervals, and periodic process physical footprints. Use the same attribution and track conventions across engines. Renderer encode durations, callback tick intervals, and GPU submissions are different measurements. A comparison requires comparable presentation, CPU, GPU and memory exports for both engines. Keep Power Profiler captures separate from this timing collection.

```sh
benchmarks/unreal-ios/benchmark compare /path/to/performance.json \
  --packs out/unreal-ios/packs --output /path/to/comparison.json
```

The input envelope is strict JSON. All artifact paths are sibling filenames and carry the SHA-256 of the referenced bytes. Keep the two IPAs, trace archives, normalized sample JSONs, and checkpoint PNGs alongside the request. The build artifact digest must identify the original build associated with the install. When the harness installed a Rust XCArchive app directly, use the [Rust evidence archive](rust/README.md#archive-a-signed-install-for-evidence) to preserve the same signed bundle and bind the later IPA copy to the original receipt. The manifest and replay digests come from the generated `index.json`. The CLI validates the bytes, cross-references declared provenance and rejects reused sessions where the protocol requires independence. The operator is responsible for collecting the tracks and recording truthful identities and observations. This tool verifies records offline and has no direct connection to the phone or Instruments.

### Performance evidence fields

The top-level fields are `schema` (`w3d-unreal-ios/performance/1`), `evidence_kind` (`manual_device`), `profile` (`forward` or `deferred`), `target_fps` (60 or 30), `scene`, `density`, `manifest_sha256`, `replay_sha256`, `device`, `builds`, `captures` and `runs`.

- `device` has `model` (`iPhone 18 Pro`), `device_id` (same opaque id throughout), and `os_version`.
- `builds` has `unreal` and `rust`. Each has `configuration` (`Shipping` or `Release`, respectively), `renderer` (the Unreal profile or `wgpu_metal`), `source_revision` (40 lowercase commit hex digits), `engine_version`, and `artifact`. Every artifact reference has `file` and lowercase `sha256`.
- `captures` has `unreal` and `rust`. Each has `build_sha256`, `manifest_sha256`, `replay_sha256`, `device`, `captured_at_utc`, `kind` (`resolved_drawable_srgb8`), `effective`, and `images` (checkpoint id to PNG artifact reference).
- Each run has `run_id`, unique `launch_id`, `session_id`, `engine`, `build_sha256`, `manifest_sha256`, `replay_sha256`, `trial`, `device`, `effective`, `started_at_utc`, `controls`, `warmup_s`, `timed_s`, `trace` (a `.trace.zip` artifact), `trace_run` (positive trace run number), and `samples` (a JSON artifact).
- `trial` has `pair_id`, `order` (`AB` or `BA`), `side` (`A` or `B`) and `position` (1 or 2 in recorded order). Time is a UTC timestamp such as `2026-12-17T10:00:00Z`.
- `controls` has numeric `brightness_percent`, `refresh_rate_hz: 60`, `low_power_mode: false`, `power: "battery_only"`, `thermal_states` (one stable state of `nominal` or `fair`), and known text for `posture`, `background_activity`, and `network`.
- `effective` has `render_px` and `output_px` (both arrays equal to the selected manifest extent), `render_scale: 1.0`, `msaa_samples` (4 or 1), `aa` (`msaa` or `none`), `target_fps`, `orientation: "portrait"`, `color_space: "srgb_target_linear_math"`, `dynamic_resolution: false`, `hdr: false` (output), `mobile_hdr_intermediate` (true for Unreal, false for Rust), `tone_mapping: "disabled"`, `upscaling: "none"`, `frame_generation: false`, `feature_quality: "m0_fixed_v1"`, `local_light_count` and sorted `active_features` copied from the observed manifest feature set.
- Each normalized sample file has `schema: "w3d-unreal-ios/samples/1"`, `trace_sha256`, `trace_run`, `run_id`, `method: "ios_instruments_app_present_v1"`, `frames` (in order as rows of `[cpu_ms, gpu_ms, present_interval_ms]`), and `phys_footprint_bytes` (process footprint series sampled at 1–2 Hz in the measured window). Exclude warmup from these series and match the fixed timed interval to within 50 ms.

Image equivalence uses the shared SSIM implementation with global SSIM ≥ 0.99, minimum tile SSIM ≥ 0.95, and absolute foreground coverage delta ≤ 0.05. A blank checkpoint in a geometry-bearing scene fails its minimum coverage. The image-gate report contains the input image hashes. Any missing or mismatched artifact stops qualification.

CPU/GPU p95, presentation interval p95 and p99, and process peak physical footprint each receive a paired 95% bootstrap interval over the median ratio. Parity requires that every interval exclude a Rust slowdown above 5%, both apps meet at most 1% missed deadlines in every run, and the image gate passes. Improvement additionally requires the GPU p95 interval to establish a speedup. The declared target controls deadline accounting. Misses use the larger of the count from late intervals and stalls or the shortfall in the number of intervals expected across the observed window. The two estimates can count the same missed deadlines. A material AB versus BA difference, or an interval which cannot settle the 5% boundary, is inconclusive. If both sides miss the pacing gate, choose a separately captured lower-quality or lower-FPS comparison when supported. Leave the original result in the record. The comparison report keeps sample summaries and shows battery as `NOT_MEASURED`. Its `qualification` applies to one workload and setting. `IMPROVEMENT` names GPU p95 as its metric. Engine-wide performance, energy and startup stay `NOT_EVALUATED`. Synthetic evidence does not qualify even at workload scope.

## Sample process footprint

With a new, complete image gate for the installed builds, use `replay --footprint` for both apps in the approved device window. The example uses aligned IFC, Mobile Forward 4× and a 60 Hz target. Set `PACK_ROOT`, `SESSION`, `DEVICE_UDID`, `STARTED_AT` and `DEADLINE` for that session. Use a fresh run number for each pair.

```sh
for engine in unreal rust
do
  python3 -B benchmarks/unreal-ios/device.py --packs "$PACK_ROOT" --out "$SESSION" \
    --density ifc_v1 --fps 60 --udid "$DEVICE_UDID" \
    --started-at "$STARTED_AT" --deadline "$DEADLINE" \
    replay --engine "$engine" --profile forward --run 1 --footprint || break
done

python3 -B benchmarks/unreal-ios/device.py --packs "$PACK_ROOT" --out "$SESSION" \
  --density ifc_v1 --fps 60 footprint-pair --profile forward --run 1
```

The default replay leaves the new protocol off. Each opted-in app reads its own Darwin `task_vm_info.phys_footprint` in bytes on the first measured callback of each elapsed second, including second zero. Sampling excludes warm-up, checkpoints and the end boundary. The offline command rechecks the gates, raw app reports, installed builds, session and sample receipts. It requires a whole-second workload duration, a successful read in every second of both runs, and a replay boundary no more than 50 ms late. Missing or invalid samples leave the diagnostic unavailable.

The JSON reports each sampled peak, read timing and maximum same-slot skew on the two clocks relative to each replay start. Treat it as a process-memory observation for this pair. Sampling can miss short-lived peaks. It provides no per-frame timing, energy estimate or evidence for the timing comparator's Instruments sample schema.

### Retained IFC footprint measurements

Both sessions used the all-resident, unlit `U03/ifc_v1` workload with 23 meshes and 1,736,385 triangles at 1208 × 2624, Forward 4× MSAA and a 60 Hz target on a physical iPhone 18 Pro. Fresh processes warmed up for 10 seconds before 30 seconds of 1 Hz sampling. Figures are medians of the maximum sampled footprint per run. Each paired percentage uses that pair's baseline.

| Session | Valid pairs | Valid samples | Median sampled peaks | Median paired difference |
| --- | ---: | ---: | --- | --- |
| Historical Rust Release vs UE iOS Shipping | 2 of 3 | 120 | UE 665.35 MiB → Rust 377.31 MiB | −43.29% |
| One signed Rust Release app, standard vs compact static Unlit | 3 of 3 | 180 | Standard 377.27 MiB → compact 197.74 MiB | −179.53 MiB (−47.59%) |

The historical comparison passed its three-view image gate. A launch-argument parser error prevented the first Unreal replay, leaving its Rust run unpaired. UE thermal observations were unavailable in that session. The later Rust-only run alternated standard/compact, compact/standard and standard/compact, with nominal thermal state throughout. At all three poses the new PNGs matched the prior standard PNGs byte for byte, with 18, 23 and 21 draws respectively. That run used the shipped mesh API through a local diagnostic adapter. The tracked runner's layout switch is simulator-only. Sampling can miss short-lived peaks, and the totals are for the entire app process. These sessions leave compositor cadence, GPU timing and energy unmeasured.

## Verify a controlled IFC trace offline

The controlled capture is a separate `replay --footprint --trace-diagnostic` option for aligned IFC Forward 4× at a 60 Hz target. Each 50-second Instruments recording contains a 10-second warm-up and a 30-second measured replay. It requires separately approved builds, a fresh image gate and an explicit device time window. Confirm permission for the shared GPU and display tracks, which can include metadata from other process IDs. Keep original apps, receipts, captures and exported tracks local. Stop on failed corroboration or an uncertain target or shutdown.

For a controlled trace, pass `--require-exact-ifc` to both `preflight` and `install` for the UE Forward build, even with a fresh Rust install. Omit this UE-only flag for Rust. Capture a fresh passing gate for both installs. Before recording, obtain independent authorization and keep its `trace-approval.json` in the session root and its SHA-256 separately. The approval binds the fresh gate, device window and both install receipts. See [the approval fields in the verifier](trace_session.py).

Run pairs in chronological order, UE/Rust, then Rust/UE, then UE/Rust, up to the approved pair count. A one-pair approval covers only the first UE/Rust pair.

The offline verifier takes the original signed app directories, pack and session roots and the independently retained approval digest. Set `W3D_IFC_ROOT` to the pinned local IFC source. Pass one retained slot directory, or both slot directories of an original pair. The verifier rechecks earlier slots in chronological order, bound process identity, raw trace and XML, built-in display corroboration, and the app's footprint and thermal window. The closing thermal read must finish within 50 ms of the scheduled end. Missing evidence leaves the diagnostic unavailable. A complete pair requires the same OS and stable nominal or fair thermal observations on both sides. The diagnostic describes display intervals and attributable GPU busy time over the window. Per-frame CPU time and energy are outside its scope.

```sh
python3 -B benchmarks/unreal-ios/trace_bundle.py \
  --session-root "$SESSION" --pack-root "$PACK_ROOT" \
  --rust-app "$RUST_APP" --unreal-app "$UNREAL_APP" \
  --approval-sha256 "$APPROVAL_SHA256" "$FIRST_SLOT" "$SECOND_SLOT"
```

Paired capture and independent offline verification succeeded on a physical iPhone. The records stay local. The result covers only the diagnostic replay window. Sustained performance, parity and energy require separate evidence.

## Inspect an Instruments export offline

Use [`trace_diagnostic.py`](trace_diagnostic.py) to inspect a known run inside an existing local trace. Retain the trace and export one XML file per table. Set `TRACE` to the local capture, `SCRATCH` to a new existing output directory, and `RUN` to the run number.

```sh
xcrun xctrace export --input "$TRACE" --toc --output "$SCRATCH/toc.xml"
for table in OSSignpostIntervals displayed-surfaces-interval metal-gpu-intervals
do
  xcrun xctrace export --input "$TRACE" \
    --xpath "/trace-toc/run[@number=\"$RUN\"]/data/table[@schema=\"$table\"]" \
    --output "$SCRATCH/$table.xml"
done

python3 -B benchmarks/unreal-ios/trace_diagnostic.py \
  --toc "$SCRATCH/toc.xml" --signposts "$SCRATCH/OSSignpostIntervals.xml" \
  --displayed-surfaces "$SCRATCH/displayed-surfaces-interval.xml" \
  --gpu "$SCRATCH/metal-gpu-intervals.xml" --run "$RUN" \
  --subsystem "$SUBSYSTEM" --name "$NAME" --message "$MESSAGE" --pid "$PID"
```

For Rust use subsystem `com.wgpu3d.bench.unreal.rust`, name `W3D Replay Measure` and the run ID as the message. For UE use `org.wgpu3d.mobilebench`, `render_measurement` and the app session ID. The PID must identify the measured process in that trace. Optional `--swap` checks a separately exported `display-surface-swap` table. `--expected-duration-ns` reports a duration difference and leaves the signpost window intact.

The diagnostic reports system display intervals, any direct-to-display corroboration and the union of explicitly attributed GPU busy intervals. It always sets `qualifies: false`. The XML hashes bind the exports. The operator verifies that the tables came from the stated original trace and run. Keep raw archives and exports local.

## Separate battery evidence

```sh
benchmarks/unreal-ios/benchmark battery /path/to/battery.json \
  --packs out/unreal-ios/packs --output /path/to/battery-report.json
```

Battery uses the same header fields including `builds`, with `schema: "w3d-unreal-ios/battery/1"`. Supply `runs` in the existing [Unity Power Profiler import format](../unity-ios/METHODOLOGY.md) with `engine` set to `unreal` or `rust`, build IPA SHA-256, and `controls.scene` set to `Uxx/density`. Use the identical manifest and replay hashes. Set `controls.quality` to the effective profile string such as `m0_fixed_v1/forward/msaa4@60` or `m0_fixed_v1/deferred/none1@30`. Keep the 60 Hz display refresh. Reuse the same-device, alternating-pair protocol and separate raw Power Profiler trace ZIPs from the performance captures.

The retained whole-device measurement is the sum of the 60-second settled idle, 60-second camera replay, and 60-second post-replay windows, or the equivalent 180-second full window. U10's battery protocol represents a 60-second replay slice. Battery output is provisional for at most three pairs and reports paired percentage-point differences in battery energy, with ineligible or unavailable intervals left unevaluated. App energy proxies and estimated battery life are outside this method.

For tests, explicit `--allow-synthetic` enables fixture inputs marked `synthetic`. The outputs remain marked `SYNTHETIC` and cannot qualify a comparison.
