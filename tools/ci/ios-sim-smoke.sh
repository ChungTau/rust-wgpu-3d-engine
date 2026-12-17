#!/usr/bin/env bash
#
# Lifecycle smoke test on an iOS simulator: what macOS `swift test` cannot cover (EngineUIView,
# the view side of SurfaceArbiter, DisplayLinkDriver, ViewReentrancyTests) and the demo's
# self-test. CI runs it in .github/workflows/ios-simulator.yml; the same steps run locally.
#
# Steps:
#   1. Boot a simulator: W3D_SIM_DEVICE (or --device), else the first available iPhone of the
#      newest iOS runtime.
#   2. `xcodebuild test` of the Swift package on it.
#   3. Build the iOS demo (examples/ios-demo, with xcodegen), install it, run
#      `--self-test --log-diagnostics` and wait at most 120 s for `W3D-SELFTEST PASS` or `FAIL`.
#   4. Check the PASS record: commitsAfterClose, commitsOutsideSections and createdAfterClose
#      must be present and 0, and all four frame timings must be positive.
#   5. With --background-cycles N (N > 0): launch the demo again without the self-test, send it
#      to the background N times (Settings in front for 2 s) and bring it back, then check from
#      its diagnostics log that it entered the background N times, that the same counters are
#      still 0 and that frames are presented with positive timings after the last return.
#   6. Write OUT/ios-sim-smoke.json: device, runtime, Xcode version, the self-test record, the
#      cycles, the frame timings and the final counters.
#
# Needs build/WGPU3DEngineFFI.xcframework with a simulator slice
# (tools/build/build-xcframework.sh), Xcode, xcodegen and python3.
#
# Run from anywhere; paths are resolved from this script's location.

set -euo pipefail

usage() {
    cat <<'EOF'
Usage: tools/ci/ios-sim-smoke.sh [options]

Options:
  --out DIR                 Where logs, result bundles and ios-sim-smoke.json go
                            (default: build/ios-sim-smoke).
  --device UDID             The simulator to use (default: W3D_SIM_DEVICE, else the first
                            available iPhone of the newest iOS runtime).
  --background-cycles N     Background and foreground cycles after the self-test (default 0).
  --skip-package-tests      Skip step 2 (`xcodebuild test` of the package).
  -h, --help                Show this help.

Exit status: 0 if every step passed, 1 otherwise, 2 for a usage error.
EOF
}

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
out="$root/build/ios-sim-smoke"
device="${W3D_SIM_DEVICE:-}"
cycles=0
package_tests=1
bundle="org.example.wgpu3d.demo"
selftest_timeout=120

while [[ $# -gt 0 ]]; do
    case "$1" in
        --out)
            [[ $# -ge 2 ]] || { echo "error: --out needs a directory" >&2; exit 2; }
            out="$2"
            shift
            ;;
        --device)
            [[ $# -ge 2 ]] || { echo "error: --device needs a UDID" >&2; exit 2; }
            device="$2"
            shift
            ;;
        --background-cycles)
            [[ $# -ge 2 ]] || { echo "error: --background-cycles needs a number" >&2; exit 2; }
            cycles="$2"
            shift
            ;;
        --skip-package-tests) package_tests=0 ;;
        -h | --help) usage; exit 0 ;;
        *) echo "error: unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
    shift
done

if ! [[ "$cycles" =~ ^[0-9]+$ ]]; then
    echo "error: --background-cycles must be a number: $cycles" >&2
    exit 2
fi

fail() {
    echo "error: $*" >&2
    exit 1
}

for tool in xcodebuild xcrun xcodegen python3; do
    command -v "$tool" >/dev/null 2>&1 || fail "missing tool: $tool"
done

xcframework="$root/build/WGPU3DEngineFFI.xcframework"
if ! compgen -G "$xcframework/*-simulator" >/dev/null; then
    fail "${xcframework#"$root/"} has no simulator slice; run tools/build/build-xcframework.sh"
fi
if [[ -x "$root/tools/build/check-xcframework.sh" ]]; then
    "$root/tools/build/check-xcframework.sh" || echo "warning: testing a stale XCFramework" >&2
fi

mkdir -p "$out"
out="$(cd "$out" && pwd)"
xcode_version="$(xcodebuild -version | tr '\n' ' ' | sed 's/ *$//')"
echo "==> $xcode_version; output in $out"

# ---------------------------------------------------------------------------------------------
# 1. Simulator

# Prints "udid<TAB>name<TAB>runtime" of the device $1, or of the first available iPhone of the
# newest iOS runtime when $1 is empty.
pick_device() {
    xcrun simctl list devices available -j | python3 -I -c '
import json, re, sys
wanted = sys.argv[1]
runtimes = json.load(sys.stdin)["devices"]

def version(runtime):
    match = re.search(r"iOS-([0-9-]+)$", runtime)
    return [int(p) for p in match.group(1).split("-")] if match else None

candidates = []
for runtime, devices in runtimes.items():
    for d in devices:
        if wanted:
            if d["udid"] == wanted:
                print("\t".join([d["udid"], d["name"], runtime]))
                sys.exit(0)
        elif version(runtime) and d["name"].startswith("iPhone"):
            candidates.append((version(runtime), runtime, d))
if wanted or not candidates:
    sys.exit(1)
candidates.sort(key=lambda c: c[0], reverse=True)
best = [c for c in candidates if c[0] == candidates[0][0]][0]
print("\t".join([best[2]["udid"], best[2]["name"], best[1]]))
' "$1"
}

if ! picked="$(pick_device "$device")"; then
    if [[ -n "$device" ]]; then
        fail "no available simulator with UDID $device"
    fi
    fail "no available iPhone simulator"
fi
IFS=$'\t' read -r udid device_name runtime <<<"$picked"
echo "==> Simulator: $device_name ($runtime) $udid"
xcrun simctl boot "$udid" 2>/dev/null || true
xcrun simctl bootstatus "$udid" -b >/dev/null
destination="platform=iOS Simulator,id=$udid"

# ---------------------------------------------------------------------------------------------
# 2. Package tests

if [[ $package_tests -eq 1 ]]; then
    scheme="$(cd "$root" && xcodebuild -list -json 2>/dev/null | python3 -I -c '
import json, sys
info = json.load(sys.stdin)
schemes = (info.get("workspace") or info.get("project") or {}).get("schemes", [])
for preferred in ("WGPU3DEngine-Package", "WGPU3DEngine"):
    if preferred in schemes:
        print(preferred)
        sys.exit(0)
sys.exit("no WGPU3DEngine scheme among: " + ", ".join(schemes))
')" || fail "cannot find the package's scheme with xcodebuild -list"
    echo "==> xcodebuild test -scheme $scheme"
    rm -rf "$out/package.xcresult"
    if ! (cd "$root" && xcodebuild test -scheme "$scheme" -destination "$destination" \
        -derivedDataPath "$out/dd-package" -resultBundlePath "$out/package.xcresult" \
        >"$out/package-tests.log" 2>&1); then
        tail -n 40 "$out/package-tests.log" >&2
        fail "the package tests failed on the simulator (log: $out/package-tests.log)"
    fi
    grep -E "Executed [0-9]+ tests?" "$out/package-tests.log" | tail -n 1 || true
fi

# ---------------------------------------------------------------------------------------------
# 3. Demo self-test

demo="$root/examples/ios-demo"
echo "==> Building the iOS demo"
(cd "$demo" && xcodegen generate --quiet)
if ! xcodebuild build -project "$demo/WGPU3DDemo.xcodeproj" -scheme WGPU3DDemo \
    -configuration Debug -destination "$destination" -derivedDataPath "$out/dd" \
    CODE_SIGNING_ALLOWED=NO >"$out/demo-build.log" 2>&1; then
    tail -n 40 "$out/demo-build.log" >&2
    fail "the demo did not build (log: $out/demo-build.log)"
fi
app="$out/dd/Build/Products/Debug-iphonesimulator/WGPU3DDemo.app"
[[ -d "$app" ]] || fail "the demo build produced no $app"
xcrun simctl install "$udid" "$app"

echo "==> Self-test (at most $selftest_timeout s)"
log="$out/selftest.log"
: >"$log"
xcrun simctl launch --console-pty --terminate-running-process "$udid" "$bundle" \
    --self-test --log-diagnostics >"$log" 2>&1 &
console=$!
result=""
for ((second = 0; second < selftest_timeout; second++)); do
    if grep -aq "W3D-SELFTEST PASS " "$log"; then
        result=PASS
        break
    fi
    if grep -aq "W3D-SELFTEST FAIL " "$log"; then
        result=FAIL
        break
    fi
    if ! kill -0 "$console" 2>/dev/null; then
        break
    fi
    sleep 1
done
xcrun simctl terminate "$udid" "$bundle" 2>/dev/null || true
kill "$console" 2>/dev/null || true
wait "$console" 2>/dev/null || true

if [[ -z "$result" ]]; then
    tail -n 20 "$log" >&2
    fail "no self-test result within $selftest_timeout s, or the demo exited (log: $log)"
fi
record="$(grep -a "W3D-SELFTEST $result " "$log" | tail -n 1 | tr -d '\r')"
record="${record#*"W3D-SELFTEST $result "}"
printf '%s\n' "$record" >"$out/selftest.json"
if [[ "$result" != PASS ]]; then
    echo "$record" | head -c 2000 >&2
    echo >&2
    fail "the self-test failed (log: $log)"
fi

# ---------------------------------------------------------------------------------------------
# 4. Counters and frame timings of the self-test

counters="commitsAfterClose commitsOutsideSections createdAfterClose"
frame_times="frameCPUMicrosecondsP50 frameCPUMicrosecondsP95 frameGPUMicrosecondsP50 frameGPUMicrosecondsP95"
python3 -I - "$out/selftest.json" "$counters" "$frame_times" <<'PYTHON' || fail "invalid self-test telemetry"
import json
import sys

record = json.load(open(sys.argv[1]))
snapshot = record.get("snapshot") or {}
diagnostics = snapshot.get("diagnostics")
if not isinstance(diagnostics, dict):
    sys.exit("the self-test record has no snapshot.diagnostics")
bad = []
for key in sys.argv[2].split():
    if key not in diagnostics:
        bad.append(key + " missing")
    elif diagnostics[key] != 0:
        bad.append("%s = %s" % (key, diagnostics[key]))
if bad:
    sys.exit("self-test counters: " + ", ".join(bad))
render_stats = snapshot.get("renderStats")
if not isinstance(render_stats, dict):
    sys.exit("the self-test record has no snapshot.renderStats")
timings = [render_stats.get(key) for key in sys.argv[3].split()]
for key, value in zip(sys.argv[3].split(), timings):
    if type(value) is not int or value <= 0:
        sys.exit(f"self-test frame timing {key} must be a positive integer, got {value!r}")
print("    self-test PASS in %.2f s, %d steps; %s all 0" % (
    record.get("durationMs", 0) / 1000, len(record.get("steps", [])), sys.argv[2]))
cpu_p50, cpu_p95, gpu_p50, gpu_p95 = timings
print(f"    frame times (p50/p95): CPU {cpu_p50}/{cpu_p95} µs, GPU {gpu_p50}/{gpu_p95} µs")
PYTHON

# ---------------------------------------------------------------------------------------------
# 5. Background and foreground cycles

cycles_json="null"
if [[ $cycles -gt 0 ]]; then
    echo "==> $cycles background and foreground cycles"
    container="$(xcrun simctl get_app_container "$udid" "$bundle" data)"
    diagnostics_log="$container/Documents/w3d-diagnostics.jsonl"
    baseline=0
    if [[ -f "$diagnostics_log" ]]; then
        baseline="$(wc -l <"$diagnostics_log" | tr -d ' ')"
    fi
    xcrun simctl launch --terminate-running-process "$udid" "$bundle" --log-diagnostics \
        >/dev/null
    sleep 5
    for ((cycle = 1; cycle <= cycles; cycle++)); do
        xcrun simctl launch "$udid" com.apple.Preferences >/dev/null
        sleep 2
        xcrun simctl launch "$udid" "$bundle" >/dev/null
        sleep 2
    done
    # A few periodic records (one per second while active) after the last return.
    sleep 3
    tail -n "+$((baseline + 1))" "$diagnostics_log" >"$out/cycles.jsonl"
    xcrun simctl terminate "$udid" "$bundle" 2>/dev/null || true
    xcrun simctl terminate "$udid" com.apple.Preferences 2>/dev/null || true
    if ! python3 -I - "$out/cycles.jsonl" "$cycles" "$counters" "$frame_times" \
        >"$out/cycles.json" <<'PYTHON'
import json
import sys

path, cycles, counters, frame_times = sys.argv[1:]
cycles = int(cycles)
records = []
for line in open(path, encoding="utf-8", errors="replace"):
    line = line.strip()
    if line.startswith("W3D-DIAG "):
        line = line[len("W3D-DIAG "):]
    if line.startswith("{"):
        try:
            records.append(json.loads(line))
        except ValueError:
            pass


def lifecycle(name):
    return [i for i, r in enumerate(records)
            if r.get("type") == "lifecycle" and r.get("name") == name]


problems = []
backgrounds = lifecycle("didEnterBackground")
actives = lifecycle("didBecomeActive")
if len(backgrounds) < cycles:
    problems.append("%d background entries logged, expected %d" % (len(backgrounds), cycles))
if not actives or (backgrounds and actives[-1] < backgrounds[-1]):
    problems.append("no return to the foreground after the last background entry")
last_active = actives[-1] if actives else len(records)
periodic = [r for r in records[last_active + 1:] if r.get("type") == "periodic"]
final = {}
if len(periodic) < 2:
    problems.append("fewer than 2 periodic records after the last return")
else:
    before, after = periodic[-2]["snapshot"], periodic[-1]["snapshot"]
    diagnostics = after.get("diagnostics") or {}
    for key in counters.split():
        if key not in diagnostics:
            problems.append(key + " missing")
        elif diagnostics[key] != 0:
            problems.append("%s = %s" % (key, diagnostics[key]))
        final[key] = diagnostics.get(key)
    render_stats = periodic[-1].get("renderStats")
    if not isinstance(render_stats, dict):
        problems.append("no renderStats in the last periodic record")
    else:
        timings = {key: render_stats.get(key) for key in frame_times.split()}
        for key, value in timings.items():
            if type(value) is not int or value <= 0:
                problems.append(f"{key} must be a positive integer, got {value!r}")
        final["frameTimes"] = timings
    status_before, status_after = before["status"], after["status"]
    final["presented"] = status_after.get("presented")
    final["presentedOneSecondEarlier"] = status_before.get("presented")
    if status_after.get("surface") != status_before.get("surface"):
        problems.append("the surface changed between the last two periodic records")
    elif not status_after.get("presented", 0) > status_before.get("presented", 0):
        problems.append("no frame presented in the last second (presented %s -> %s)"
                        % (status_before.get("presented"), status_after.get("presented")))
if problems:
    sys.exit("background cycles: " + "; ".join(problems))
print(json.dumps({"cycles": cycles, "backgroundEntries": len(backgrounds),
                  "final": final}, sort_keys=True))
PYTHON
    then
        fail "the background and foreground cycles failed (records: $out/cycles.jsonl)"
    fi
    cycles_json="$(cat "$out/cycles.json")"
    echo "    $cycles_json"
fi

# ---------------------------------------------------------------------------------------------
# 6. Record

python3 -I - "$out/ios-sim-smoke.json" "$out/selftest.json" "$cycles_json" "$device_name" \
    "$runtime" "$udid" "$xcode_version" "$counters" "$frame_times" <<'PYTHON'
import json
import sys

path, selftest, cycles, name, runtime, udid, xcode, counters, frame_times = sys.argv[1:]
record = json.load(open(selftest))
snapshot = record["snapshot"]
diagnostics = snapshot["diagnostics"]
render_stats = snapshot["renderStats"]
result = {
    "device": {"name": name, "runtime": runtime, "udid": udid},
    "xcode": xcode,
    "selfTest": {"result": "PASS", "record": record},
    "selfTestCounters": {key: diagnostics[key] for key in counters.split()},
    "selfTestFrameTimes": {key: render_stats[key] for key in frame_times.split()},
    "backgroundCycles": json.loads(cycles),
}
with open(path, "w") as handle:
    json.dump(result, handle, indent=2, sort_keys=True)
    handle.write("\n")
PYTHON
echo "==> PASS: $out/ios-sim-smoke.json"
