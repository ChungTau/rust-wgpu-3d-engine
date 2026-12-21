# Whole-device energy on iOS

Use the [benchmark tools](../benchmarks/unity-ios/README.md) to compare two builds of **one engine**. This offline importer reads a manual Power Profiler export and checks the archived trace digest. It neither opens Instruments nor contacts a device. Frame timings, GPU counters and simulator runs alone cannot establish energy savings.

For a Rust/Unreal comparison, use the [separate Unreal battery evidence command](../benchmarks/unreal-ios/README.md#separate-battery-evidence). Cadence reports describe scheduling and power conditions. The [replay footprint diagnostic](../benchmarks/unreal-ios/README.md#sample-process-footprint) samples app memory. The [controlled IFC trace](../benchmarks/unreal-ios/README.md#verify-a-controlled-ifc-trace-offline) corroborates a replay window and certain display, GPU and thermal observations. Energy evidence requires paired whole-device traces at the same effective rate, brightness and scene quality.

## Import a capture

From the repository root, put the JSON manifest and its source archives in one folder and run

```sh
python3 -B benchmarks/unity-ios/scripts/cli.py energy --import-power-profiler /path/to/evidence.json
```

Keep the original trace and interval records for review. The SHA-256 ties a manual export to specific archived bytes. The operator remains responsible for the declared channel, rates, clock and experimental controls. The importer has no native trace decoder and cannot certify a transcription.

## Generate a synthetic example

This produces a complete, inspectable example with three windows per capture. It uses only the local Python tests.

```sh
folder=$(mktemp -d)
PYTHONPATH=benchmarks/unity-ios/tests python3 -B - "$folder" <<'PY'
import json
import sys
from pathlib import Path
from test_energy import fixture

folder = Path(sys.argv[1])
example = fixture(folder, ("AB", "BA"))
(folder / "synthetic.json").write_text(json.dumps(example, indent=2), encoding="utf-8")
PY
python3 -B benchmarks/unity-ios/scripts/cli.py energy \
  --import-power-profiler "$folder/synthetic.json" --allow-synthetic
```

The generated manifest contains fixture identities and rates. Synthetic input requires explicit opt-in, uses a sibling `.fixture` file and yields `SYNTHETIC` for valid pairs. Keep it separate from device evidence.

## Record real runs

The [schema validator](../benchmarks/unity-ios/scripts/analysis/energy.py) requires exactly the keys shown in the example. Supply a UTF-8 JSON object of at most 4 MiB with `schema_version` 1, `evidence_kind` set to `manual_power_profiler` and a `runs` array of one to three consecutive A/B pairs.

- Give each run a unique `run_id`. Use the same `engine` (`rust` or `unity`) and a distinct, fixed `build_sha256` for each side. Use lowercase hexadecimal for every SHA-256. Under `trial`, give each pair a unique `pair_id`, alternate `order` between AB and BA, and match each `side` to its one-based `position`. Captures must agree with the recorded order and have disjoint measurement windows.
- Match every `controls` field across all runs. Keep the device identifier, OS, scene, scene and replay hashes, quality, brightness, refresh rate, low power mode, posture, pixel dimensions, background activity and network conditions fixed. Match the tool version and starting thermal state too.
- Record `power_states` and `thermal_states` in observation order. Eligible runs stay on `battery_only` and at a single known thermal state (`nominal`, `fair`, `serious` or `critical`). Wired or MagSafe charging and thermal transitions invalidate comparisons. Use `unknown` for unobserved power or thermal state.
- In `source`, supply `kind` as `power_profiler`, `capture_environment` as `offline_ios_device`, `clock` as `trace_monotonic_ms`, `channel` as `whole_device` and `unit` as `percent_battery_energy_per_hour`. Preserve `tool_version`, `track_reference` and `window_reference` so someone can reproduce the export. Give the sibling `.trace.zip` filename (at most 512 MiB), its SHA-256 and a positive `trace_run`. Each archive digest and run number combination must be unique. Use ISO 8601 UTC timestamps ending in Z with up to millisecond precision for `captured_at_utc` (trace origin) and `exported_at_utc` (after measurement).
- Use the same `windows` layout throughout. Record either three contiguous 60,000 ms phases in order (`settled_idle`, `camera_replay`, `post_replay_idle`) or one 180,000 ms `full` window. All start and end values are integer milliseconds from the trace origin. Cover each window exactly with consecutive, non-overlapping `samples`. Use the interval mean for `rate`. For a missing interval use JSON `null` and supply `missing_reason`.

## Read the result

The report integrates each interval as `rate × duration_ms / 3,600,000`, sums the consumed percentage of battery energy and reports B minus A in **percentage points** per pair and window. A negative difference means B consumed less in that window. Keep the individual pairs and controls alongside any summary. These measurements give neither absolute mWh nor a runtime prediction.

| Exit | Status | Interpretation |
| --- | --- | --- |
| 0 | `IMPORTED` or `SYNTHETIC` | The report identifies its source and the manifest digest. |
| 2 | `INVALID` | Correct a malformed record, inconsistent controls, archive error or missing synthetic opt-in. |
| 3 | `NOT_MEASURED` or `INELIGIBLE` | Consult the reasons. Affected differences are null. |
| 3 | `BLOCKED` | The bare `energy` command has no capture to import. |
