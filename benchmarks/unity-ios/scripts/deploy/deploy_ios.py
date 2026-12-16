"""Deploy and execute benchmark runs on physical iOS devices via `xcrun devicectl` and `xctrace`."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import plistlib
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPTS_DIR / "analysis") not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR / "analysis"))
if str(SCRIPTS_DIR / "capture") not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR / "capture"))
if str(SCRIPTS_DIR / "build") not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR / "build"))

from build_rust_ios import BUILD_SUMMARY_PATH, app_fingerprint, discover_available_device_udid  # noqa: E402
from compare import SCHEMA_VERSION  # noqa: E402
from image_compare import (  # noqa: E402
    CAPTURE_KIND_IN_APP,
    RUST_CAPTURE_IN_APP,
    RUST_CAPTURE_XCUITEST,
    capture_method_kind,
    checkpoint_index_problems,
    export_xcresult_capture,
)
from parse_xctrace import parse_metal_trace, parse_time_profile  # noqa: E402
import unity_variants  # noqa: E402
from stats import analyze_frame_intervals  # noqa: E402

BENCH_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = BENCH_ROOT.parents[1]
OUT_ROOT = REPO_ROOT / "out" / "unity-ios-phase0"
BUILDS_DIR = OUT_ROOT / "builds"
MANIFESTS_DIR = OUT_ROOT / "manifests"
RUNS_DIR = OUT_ROOT / "runs"

RUST_BUNDLE_ID = "com.wgpu3d.bench.phase0.rust"
SHELL_BUNDLE_ID = "com.wgpu3d.bench.phase0.shell"
# The Forward app's; each renderer variant's is in the suite spec (unity_variants.bundle_id) and
# in the Unity build summary (`builds[].bundle_id`).
UNITY_BUNDLE_ID = unity_variants.bundle_id(unity_variants.FORWARD)
UNITY_SHELL_BUNDLE_ID = "com.wgpu3d.bench.phase0.unity.shell"


def make_run_id(engine: str, scenario: str, density: str) -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    short = uuid.uuid4().hex[:6]
    safe_density = re.sub(r"[^a-zA-Z0-9_-]", "", density)
    return f"{ts}-{engine}-{scenario}-{safe_density}-{short}"


# ---------------------------------------------------------------------------------------------
# `devicectl device process launch` retry. The launch intermittently fails before the app runs with
# CoreDeviceError 10002 ("The application failed to launch") whose underlying error is POSIX 22
# (EINVAL). It cleared on a plain retry; it was seen only when the suite ran from a detached
# (`nohup`) shell (REPRODUCIBILITY.md, "Launch failures"). Only that signature is retried: any other
# error, or any output of the app itself, is a real result and is recorded as it is.

# (top-level domain, code, underlying domain, code) of launch failures that are retried.
TRANSIENT_LAUNCH_ERRORS: frozenset[tuple[str, int, str, int]] = frozenset(
    {("com.apple.dt.CoreDeviceError", 10002, "NSPOSIXErrorDomain", 22)}
)
LAUNCH_MAX_ATTEMPTS = 4
# Waits before attempts 2, 3, 4 (seconds).
LAUNCH_BACKOFF_S: tuple[float, ...] = (3.0, 6.0, 12.0)
DONE_MARKER = "W3D-PHASE0-DONE "
_ERROR_CODE_RE = re.compile(r"\(([A-Za-z][\w.]*) error (-?\d+)(?: \(0x[0-9a-fA-F]+\))?\)")


def parse_launch_errors(output: str) -> list[tuple[str, int]]:
    """(domain, code) of every `(<domain> error <code> ...)` devicectl printed, outermost first."""
    return [(m.group(1), int(m.group(2))) for m in _ERROR_CODE_RE.finditer(output)]


def classify_launch_failure(output: str) -> tuple[bool, str | None]:
    """(transient, description) of one launch's console output.

    Transient only if the app never reported (no DONE payload, no app output after the launch
    line) and devicectl's error chain matches `TRANSIENT_LAUNCH_ERRORS` exactly: the top-level error
    and the underlying one. Anything else (no error, another code, 10002 with another cause) is not
    retried. The description is the error chain, or None if devicectl reported no error."""
    errors = parse_launch_errors(output)
    if not errors:
        return False, None
    desc = " / ".join(f"{d} {c}" for d, c in errors)
    if DONE_MARKER in output:
        return False, desc
    top = errors[0]
    for domain, code in errors[1:]:
        if (top[0], top[1], domain, code) in TRANSIENT_LAUNCH_ERRORS:
            return True, desc
    return False, desc


def _launch_with_console(cmd: list[str], timeout_s: float) -> tuple[str, int | None]:
    """Run `devicectl device process launch --console` until the app prints its DONE line, an
    unhandled exception, or the timeout; returns the console text and devicectl's exit code (None
    if it was terminated)."""
    import os
    import select

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    buf = bytearray()
    deadline = time.monotonic() + timeout_s
    if proc.stdout is not None:
        fd = proc.stdout.fileno()
        while time.monotonic() < deadline:
            rem = max(0.1, min(0.5, deadline - time.monotonic()))
            ready, _, _ = select.select([fd], [], [], rem)
            if ready:
                chunk = os.read(fd, 4096)
                if not chunk:
                    break
                buf.extend(chunk)
                text_so_far = buf.decode("utf-8", errors="replace")
                if DONE_MARKER in text_so_far:
                    time.sleep(0.5)
                    proc.terminate()
                    break
                if "UnityException:" in text_so_far or "Unhandled Exception:" in text_so_far:
                    time.sleep(0.5)
                    proc.terminate()
                    break
            elif proc.poll() is not None:
                break
    returncode = proc.poll()
    if returncode is None:
        proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)
    return buf.decode("utf-8", errors="replace"), returncode


def launch_with_retry(
    cmd: list[str],
    timeout_s: float,
    log_dir: Path | None = None,
    launcher: Any = None,
    sleep: Any = None,
    max_attempts: int = LAUNCH_MAX_ATTEMPTS,
    backoff_s: tuple[float, ...] = LAUNCH_BACKOFF_S,
) -> tuple[str, list[dict[str, Any]]]:
    """Launch, retrying a transient launch failure (`classify_launch_failure`) at most
    `max_attempts` times in all, waiting `backoff_s[i]` before attempt i + 2. Returns the last
    attempt's output and one entry per attempt (the run record's `launch_attempts`); the output of
    every failed attempt is kept in `log_dir/launch-attempt-<n>.log`."""
    launcher = launcher or _launch_with_console
    sleep = sleep or time.sleep
    attempts: list[dict[str, Any]] = []
    output = ""
    for attempt in range(1, max_attempts + 1):
        started = datetime.now(timezone.utc).isoformat()
        output, returncode = launcher(cmd, timeout_s)
        transient, error = classify_launch_failure(output)
        entry: dict[str, Any] = {"attempt": attempt, "started_utc": started, "returncode": returncode, "error": error}
        if not transient:
            entry["outcome"] = "launched" if (error is None or DONE_MARKER in output) else "failed"
            attempts.append(entry)
            break
        if log_dir is not None:
            log_dir.mkdir(parents=True, exist_ok=True)
            (log_dir / f"launch-attempt-{attempt}.log").write_text(output, encoding="utf-8")
        if attempt == max_attempts:
            entry["outcome"] = "transient_failure_gave_up"
            attempts.append(entry)
            print(f"warning: launch failed {attempt} times with a transient error ({error}); giving up", file=sys.stderr)
            break
        wait = backoff_s[min(attempt - 1, len(backoff_s) - 1)] if backoff_s else 0.0
        entry["outcome"] = "transient_failure_retried"
        entry["backoff_s"] = wait
        attempts.append(entry)
        print(f"warning: transient launch failure ({error}), attempt {attempt}/{max_attempts}; retrying in {wait:.0f} s", file=sys.stderr)
        sleep(wait)
    return output, attempts


def record_exit_code(records: list[dict[str, Any]]) -> int:
    """Exit code of a measuring command: 0 only if every record it wrote is PASS or PROVISIONAL
    (no records at all is a failure too)."""
    if not records:
        return 1
    return 0 if all(r.get("status") in {"PASS", "PROVISIONAL"} for r in records) else 1


# ---------------------------------------------------------------------------------------------
# Idle with a Metal System Trace (both engines): GPU work of the app inside its idle windows.

# Length of the Rust app's idle suite after its first frame (BenchRunner.runIdleSuite: three 5 s
# quiet windows with their lead-ins, the 3 s M2 probe and the wake check), plus margin.
RUST_IDLE_SUITE_S = 30.0
# Windows in which an on-demand engine must submit nothing (the Rust app checks the same ones with
# its own counters). The M2 probe window is reported separately.
IDLE_QUIET_WINDOWS = ("static_scene", "after_camera_stop", "after_upload")


def idle_trace_metrics(trace_summary: dict[str, Any]) -> dict[str, Any]:
    """Idle metrics of a Metal System Trace (`parse_metal_trace(..., signpost_name="idle-window")`):
    GPU busy time and GPU frames of the app in every idle window and in total. Unity has one
    window (its message is the scene label), Rust one per quiet window plus the M2 probe."""
    per = trace_summary.get("per_window") or []
    windows = [
        {
            "label": w.get("message") or w.get("name") or "idle-window",
            "duration_ms": w.get("duration_ms"),
            "gpu_busy_ms": w.get("gpu_busy_ms"),
            "gpu_frames": w.get("gpu_frames"),
        }
        for w in per
    ]
    quiet = [w for w in windows if w["label"] in IDLE_QUIET_WINDOWS] or [w for w in windows if w["label"] != "multi_engine_m2"]
    return {
        "idle_trace_windows": windows,
        "idle_trace_gpu_busy_ms": sum(float(w["gpu_busy_ms"] or 0.0) for w in quiet) if quiet else None,
        "idle_trace_gpu_frames": sum(int(w["gpu_frames"] or 0) for w in quiet) if quiet else None,
    }


def idle_trace_disagreement(engine: str, app_metrics: dict[str, Any], idle_trace: dict[str, Any]) -> str | None:
    """A warning when the trace shows GPU work of the app in a quiet idle window, or has no idle
    window at all. For Rust the app's own counters said zero submissions, so a disagreement makes
    the run PROVISIONAL."""
    if not idle_trace.get("idle_trace_windows"):
        return "idle trace has no idle-window signpost; GPU idle work not measured"
    frames = idle_trace.get("idle_trace_gpu_frames") or 0
    busy = idle_trace.get("idle_trace_gpu_busy_ms") or 0.0
    if frames > 0 or busy > 0.0:
        claim = " although the app counted zero submissions" if engine == "rust" and app_metrics.get("single_engine_zero_submissions") else ""
        return f"idle trace shows {frames} GPU frame(s), {busy:.3f} ms GPU busy in quiet idle windows{claim}"
    return None


# Startup clock of records that predate the common process-start clock (or have none).
UNKNOWN_CLOCK = "unknown"


def unity_summary_entry(
    shell: bool, variant: str | None = None, summary_path: Path | None = None
) -> dict[str, Any] | None:
    """The Unity build summary's entry of the shell, or of the benchmark app of `variant` (default
    forward); an entry without a variant is a Forward build (older summaries). None if not built."""
    try:
        summary = json.loads((summary_path or UNITY_SUMMARY_PATH).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    name = "UnityBenchShell" if shell else "UnityBench"
    want = variant or unity_variants.FORWARD
    for entry in summary.get("builds") or []:
        if not isinstance(entry, dict) or entry.get("name") != name:
            continue
        if shell or unity_variants.entry_variant(entry) == want:
            return entry
    return None


def unity_bench_bundle_id(variant: str | None = None, summary_path: Path | None = None) -> str:
    """The bundle id of the Unity benchmark app of `variant`: the build summary's, else the spec's."""
    entry = unity_summary_entry(False, variant, summary_path)
    return str((entry or {}).get("bundle_id") or unity_variants.bundle_id(variant or unity_variants.FORWARD))


def built_unity_variants(summary_path: Path | None = None) -> list[str]:
    """The renderer variants whose Unity benchmark app the build summary records."""
    return [v for v in unity_variants.variants() if unity_summary_entry(False, v, summary_path)]


def discover_unity_app(shell: bool = False, variant: str | None = None) -> Path | None:
    """The built Unity app: the shell, or the benchmark app of `variant` (default forward)."""
    if not shell and variant not in (None, unity_variants.FORWARD):
        entry = unity_summary_entry(False, variant)
        if entry and entry.get("app_path") and Path(entry["app_path"]).is_dir():
            return Path(entry["app_path"])
        derived_name = unity_variants.VARIANT_DIRS[variant][1]
    else:
        derived_name = "DerivedData-unity-shell" if shell else "DerivedData-unity"
    products_dir = BUILDS_DIR / derived_name / "Build" / "Products" / "Release-iphoneos"
    if not products_dir.is_dir():
        return None
    apps = sorted(products_dir.glob("*.app"))
    return apps[0] if apps else None


def app_bundle_identifier(app_path: Path | None) -> str | None:
    """CFBundleIdentifier of a built .app (None if it has no readable Info.plist)."""
    try:
        with (Path(app_path) / "Info.plist").open("rb") as fh:  # type: ignore[arg-type]
            value = plistlib.load(fh).get("CFBundleIdentifier")
    except (OSError, TypeError, ValueError, plistlib.InvalidFileException):
        return None
    return str(value) if value else None


def bundle_id_mismatch(app_path: Path | None, bundle_id: str) -> str | None:
    """Why the app at `app_path` is not the one with `bundle_id`; None if it is (or cannot tell)."""
    have = app_bundle_identifier(app_path)
    if have is None or have == bundle_id:
        return None
    return f"{app_path} is {have}, not {bundle_id}: it is another renderer variant's app (rebuild that variant)"


def _bundle_process_name(app_path: Path | None, default_name: str) -> str:
    if app_path and (app_path / "Info.plist").is_file():
        try:
            with (app_path / "Info.plist").open("rb") as fh:
                plist = plistlib.load(fh)
            exe = plist.get("CFBundleExecutable") or plist.get("CFBundleName")
            if exe:
                return str(exe)
        except Exception:
            pass
    return default_name


def deploy_app(
    app_path: Path,
    udid: str | None = None,
    bundle_id: str | None = None,
    also_expected: dict[str, str | None] | None = None,
    run: Any = None,
    ledger_path: Path | None = None,
) -> dict[str, Any] | None:
    """Install an app on the device. With `bundle_id` (one of the suite's own), stale installs of
    `also_expected` (e.g. the UI-test runner) are removed first (`remove_stale_installs`); the app
    itself is never uninstalled, even if the ledger does not know it (e.g. installed from another
    checkout): `devicectl install` replaces it in place (listed under "replaced"). Uninstalling
    and reinstalling can leave the device refusing every launch of the team's apps ("profile not
    explicitly trusted"). The install is recorded in the install ledger. Returns the stale-install
    report, None without `bundle_id`."""
    run = run or subprocess.run
    target = udid or discover_available_device_udid()
    if not target:
        raise RuntimeError("No available paired physical iOS device found via devicectl.")
    if not app_path.exists():
        raise FileNotFoundError(f"App bundle not found: {app_path}")
    report = None
    if bundle_id:
        # Installing another bundle id than the ledger records would label the runs with the wrong
        # app (the Forward app ran as Forward+ this way).
        mismatch = bundle_id_mismatch(app_path, bundle_id)
        if mismatch:
            raise RuntimeError(mismatch)
    fingerprint = app_fingerprint(app_path) if bundle_id else None
    if bundle_id:
        report = remove_stale_installs(
            "device", target, {bundle_id: fingerprint, **(also_expected or {})}, run=run, ledger_path=ledger_path, reinstall={bundle_id}
        )
    run(["xcrun", "devicectl", "device", "install", "app", "--device", target, str(app_path)], check=True)
    if bundle_id:
        record_installs("device", target, {bundle_id: fingerprint}, ledger_path=ledger_path)
    return report


def _run_device(
    *,
    engine: str,
    baseline_id: str,
    engine_version: str,
    build_configuration: str,
    bundle_id: str,
    process_name: str,
    scenario: str,
    density: str = "default",
    mode: str = "bench",
    target_fps: int = 60,
    msaa: int = 4,
    warmup_s: float = 2.0,
    settle_s: float = 1.0,
    measure_s: float = 6.0,
    checkpoint_dwell_s: float = 0.2,
    with_metal_trace: bool = False,
    with_time_profiler: bool = False,
    multi_engine_idle: bool = True,
    udid: str | None = None,
    trial: dict[str, Any] | None = None,
    build_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    target = udid or discover_available_device_udid()
    if not target:
        raise RuntimeError("No available physical iOS device found.")

    run_id = make_run_id(engine, scenario, density)
    run_dir = RUNS_DIR / run_id
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)
    (run_dir / "traces").mkdir(parents=True, exist_ok=True)
    (run_dir / "screenshots").mkdir(parents=True, exist_ok=True)

    manifest_key = f"{scenario}_{density}"
    manifest_path = MANIFESTS_DIR / manifest_key / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    manifest_hash = manifest.get("asset_hashes", {}).get("manifest_content_sha256", "unknown")

    launch_args = [
        "--scene", scenario,
        "--density", density,
        "--mode", mode,
        "--target-fps", str(target_fps),
        "--msaa", str(msaa),
        "--warmup", str(warmup_s),
        "--settle", str(settle_s),
        "--measure", str(measure_s),
        "--checkpoint-dwell", str(checkpoint_dwell_s),
        "--run-id", run_id,
    ]
    if engine == "rust":
        launch_args.extend(["--baseline-id", baseline_id])
        if multi_engine_idle:
            launch_args.append("--multi-engine-idle")

    stdout_log = run_dir / "logs" / "stdout.log"
    trace_summary: dict[str, Any] | None = None
    tp_summary: dict[str, Any] | None = None
    signpost_name = "idle-window" if mode == "idle" else "bench-window"
    # The Rust idle suite runs its own fixed windows (RUST_IDLE_SUITE_S), whatever --measure says.
    idle_extra_s = RUST_IDLE_SUITE_S if (engine == "rust" and mode == "idle") else 0.0
    launch_attempts: list[dict[str, Any]] = []

    if with_metal_trace or with_time_profiler:
        template = "Metal System Trace" if with_metal_trace else "Time Profiler"
        trace_path = run_dir / "traces" / f"{template.lower().replace(' ', '-')}.trace"
        time_limit = int(warmup_s + settle_s + measure_s + idle_extra_s + 10)
        cmd = [
            "xcrun",
            "xctrace",
            "record",
            "--device",
            target,
            "--template",
            template,
            "--instrument",
            "os_signpost",
            "--time-limit",
            f"{time_limit}s",
            "--output",
            str(trace_path),
            "--launch",
            "--",
            bundle_id,
            *launch_args,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        stdout_log.write_text(proc.stdout + "\n" + proc.stderr, encoding="utf-8")
        if trace_path.exists():
            if with_metal_trace:
                trace_summary = parse_metal_trace(trace_path, process_substring=process_name, signpost_name=signpost_name)
            else:
                tp_summary = parse_time_profile(trace_path, signpost_name=signpost_name, process_substring=process_name)
                (run_dir / "traces" / "cpu-hotspots.json").write_text(json.dumps(tp_summary, indent=2) + "\n", encoding="utf-8")
    else:
        cmd = [
            "xcrun",
            "devicectl",
            "device",
            "process",
            "launch",
            "--terminate-existing",
            "--console",
            "--device",
            target,
            bundle_id,
            *launch_args,
        ]
        timeout_s = int(warmup_s + settle_s + measure_s + idle_extra_s + 45)
        output, launch_attempts = launch_with_retry(cmd, timeout_s, log_dir=run_dir / "logs")
        stdout_log.write_text(output, encoding="utf-8")

    # Copy container Documents/bench-runs/<run_id> from device
    container_dest = run_dir / "device_container"
    container_dest.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "xcrun",
            "devicectl",
            "device",
            "copy",
            "from",
            "--device",
            target,
            "--domain-type",
            "appDataContainer",
            "--domain-identifier",
            bundle_id,
            "--source",
            f"Documents/bench-runs/{run_id}",
            "--destination",
            str(container_dest),
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    # Copy exported screenshots if present in container
    for png in sorted(container_dest.rglob("*.png")):
        dest_png = run_dir / "screenshots" / png.name
        dest_png.write_bytes(png.read_bytes())

    done_payload: dict[str, Any] = {}
    for search_file in [container_dest / "measurements.json", container_dest / run_id / "measurements.json"]:
        if search_file.is_file():
            done_payload = json.loads(search_file.read_text(encoding="utf-8-sig"))
            break
    if not done_payload:
        for line in stdout_log.read_text(encoding="utf-8", errors="replace").splitlines():
            if "W3D-PHASE0-DONE " in line:
                raw_json = line.split("W3D-PHASE0-DONE ", 1)[1].strip()
                done_payload = json.loads(raw_json)
                break

    frames_csv_src = next(
        (p for p in [container_dest / "frames.csv", container_dest / run_id / "frames.csv"] if p.is_file()),
        None,
    )
    intervals_ms: list[float] = []
    if frames_csv_src is not None:
        (run_dir / "frames.csv").write_text(frames_csv_src.read_text(encoding="utf-8"), encoding="utf-8")
        for idx, row in enumerate((run_dir / "frames.csv").read_text(encoding="utf-8").splitlines()):
            if idx == 0 or not row.strip():
                continue
            cols = row.split(",")
            if len(cols) >= 3:
                try:
                    dt = float(cols[2])
                    if dt > 0:
                        intervals_ms.append(dt)
                except ValueError:
                    pass

    interval_stats = analyze_frame_intervals(intervals_ms, target_fps=target_fps) if intervals_ms else {}
    app_metrics = done_payload.get("metrics", {})
    if interval_stats:
        app_metrics.setdefault("frame_interval_p50_ms", interval_stats.get("p50"))
        app_metrics.setdefault("frame_interval_p90_ms", interval_stats.get("p90"))
        app_metrics.setdefault("frame_interval_p95_ms", interval_stats.get("p95"))
        app_metrics.setdefault("frame_interval_p99_ms", interval_stats.get("p99"))
        app_metrics.setdefault("delivered_fps", interval_stats.get("delivered_fps"))
        app_metrics.setdefault("missed_deadline_rate", interval_stats.get("missed_rate"))
        app_metrics.setdefault("missed_deadlines", interval_stats.get("missed_deadlines"))

    warnings: list[str] = []
    if trace_summary is not None and mode == "idle":
        # Every idle window of the trace, not only the last: the Rust suite has several (static,
        # after camera stop, after upload, M2 probe), Unity one.
        idle_trace = idle_trace_metrics(trace_summary)
        app_metrics.update(idle_trace)
        disagreement = idle_trace_disagreement(engine, app_metrics, idle_trace)
        if disagreement:
            warnings.append(disagreement)
            print(f"warning: {disagreement}", file=sys.stderr)
    if trace_summary is not None:
        app_metrics["gpu_busy_total_ms"] = trace_summary.get("gpu_busy_total_ms")
        app_metrics["estimated_gpu_frames"] = trace_summary.get("estimated_gpu_frames")
        app_metrics["gpu_busy_per_frame_ms"] = trace_summary.get("gpu_busy_per_frame_ms")
        app_metrics["compute_per_frame_ms"] = trace_summary.get("compute_per_frame_ms")
        app_metrics["other_process_gpu_pct"] = trace_summary.get("other_process_gpu_pct")
        app_metrics["gpu_performance_states_ns"] = trace_summary.get("gpu_performance_states_ns")
        (run_dir / "traces" / "trace-summary.json").write_text(json.dumps(trace_summary, indent=2) + "\n", encoding="utf-8")

    if with_time_profiler:
        cpu_per_frame, cpu_warning = cpu_time_per_frame(tp_summary, app_metrics.get("presented_frames"))
        # None, never 0.0, when nothing was measured: compare then reports NOT_MEASURED.
        app_metrics["cpu_process_time_per_frame_ms"] = cpu_per_frame
        if cpu_per_frame is not None and tp_summary and tp_summary.get("render_thread_cpu_ms") is not None:
            app_metrics["cpu_render_thread_time_per_frame_ms"] = tp_summary["render_thread_cpu_ms"] / app_metrics["presented_frames"]
        if cpu_warning:
            warnings.append(cpu_warning)
            print(f"warning: {cpu_warning}", file=sys.stderr)

    device_facts = read_device_facts(target)
    app_device = done_payload.get("device_info") or {}
    status = done_payload.get("status", "FAIL" if not done_payload else "PASS")
    errors = list(done_payload.get("errors", [])) if done_payload else ["Did not receive W3D-PHASE0-DONE payload"]
    if not done_payload and launch_attempts and launch_attempts[-1]["outcome"] != "launched":
        errors.append(f"launch failed after {len(launch_attempts)} attempt(s): {launch_attempts[-1].get('error')}")
    if warnings and status == "PASS" and mode == "idle" and any(w.startswith("idle trace") for w in warnings):
        status = "PROVISIONAL"
    if engine == "unity" and scenario != "S00" and done_payload:
        # A Unity app that did not run its renderer's light loop (e.g. Forward+ shading only the
        # per-object 8 lights) measured another workload: not comparable, and said so loudly.
        loop = unity_variants.light_loop_problem((build_info or {}).get("renderer_variant"), done_payload.get("render_features"))
        if loop:
            status = "INVALID" if status in {"PASS", "PROVISIONAL"} else status
            errors.append(loop)
            print(f"ERROR: {loop}", file=sys.stderr)
    if device_facts["product_type"] == "unknown":
        # A run that cannot be tied to a device model is not comparable.
        status = "INVALID" if status in {"PASS", "PROVISIONAL"} else status
        errors.append("device product type unknown (devicectl info details gave none)")
    result_record = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "baseline_id": baseline_id,
        "engine": engine,
        "engine_version": engine_version,
        "build_configuration": build_configuration,
        "suite_version": "0.1.0",
        "scenario": scenario,
        "scene_density": density,
        "scene_manifest_hash": manifest_hash,
        "asset_hashes": manifest.get("asset_hashes", {}).get("payloads", {}),
        "device": {
            "model": device_facts["model"],
            "product_type": device_facts["product_type"],
            "soc": "unknown",
            "gpu_name": str(app_device.get("gpu_name") or "unknown"),
            "gpu_family": str(app_device.get("gpu_family") or "unknown"),
            "reality": "physical",
        },
        "os_version": device_facts["os_version"],
        "render_settings": {
            "width_px": done_payload.get("width_px"),
            "height_px": done_payload.get("height_px"),
            "target_fps": target_fps,
            "msaa": msaa,
            "render_scale": 1.0,
            "dynamic_resolution": False,
            "color_space": "srgb_target_linear_math" if engine == "rust" else "linear_metal_srgb_backbuffer",
            "render_mode": done_payload.get("render_mode", "onDemand" if mode == "idle" else "continuous"),
        },
        "workload_duration_s": measure_s,
        "measurement_method": "xctrace_metal_system_trace" if with_metal_trace else ("xctrace_time_profiler" if with_time_profiler else f"app_{mode}"),
        "thermal_state": done_payload.get("thermal_state", {"initial": "unknown", "final": "unknown", "max_observed": "unknown"}),
        "status": status,
        "affected_findings": done_payload.get("affected_findings", []),
        "metrics": app_metrics,
        "errors": errors,
        "evidence_paths": [str(run_dir.relative_to(REPO_ROOT)) if run_dir.is_relative_to(REPO_ROOT) else str(run_dir)],
    }
    if trial is not None:
        result_record["trial"] = trial
    if build_info is not None:
        result_record["build"] = build_info
    if "render_features" in done_payload:
        result_record["render_features"] = done_payload["render_features"]
    if mode == "startup" or "startup_clock" in done_payload:
        # Which clock the startup metrics were measured with; compare refuses to compare startup
        # records whose sources differ (records from before the common clock have none: unknown).
        result_record["startup_clock"] = done_payload.get("startup_clock") or {"source": UNKNOWN_CLOCK}
    if launch_attempts:
        result_record["launch_attempts"] = launch_attempts
    if warnings:
        result_record["warnings"] = warnings
    (run_dir / "measurements.json").write_text(json.dumps(result_record, indent=2) + "\n", encoding="utf-8")
    return result_record


def cpu_time_per_frame(tp_summary: dict[str, Any] | None, frames: Any) -> tuple[float | None, str | None]:
    """Whole-process sampled CPU time per presented frame inside the bench-window, and a warning
    when it was not measured. The engines split rendering across different threads, so only the
    process total is compared. No trace, no window, no sample of the target process or no
    presented frames give (None, why): a filter that matches nothing is not 0 ms."""
    if tp_summary is None:
        return None, "Time Profiler: no trace was recorded; CPU time not measured"
    if not tp_summary.get("window_used"):
        return None, "Time Profiler: no bench-window signpost in the trace; CPU time not measured"
    cpu_ms = tp_summary.get("process_cpu_ms")
    if cpu_ms is None or not tp_summary.get("window_samples"):
        why = tp_summary.get("not_measured_reason") or "no samples in the bench-window"
        return None, f"Time Profiler: {why}; CPU time not measured"
    if not isinstance(frames, (int, float)) or isinstance(frames, bool) or frames <= 0:
        return None, "Time Profiler: the app reported no presented frames; CPU time not measured"
    return cpu_ms / frames, None


def _find_key(node: Any, key: str) -> Any:
    """First value of `key` anywhere in a JSON tree (devicectl nests its properties)."""
    if isinstance(node, dict):
        if key in node and not isinstance(node[key], (dict, list)):
            return node[key]
        for v in node.values():
            found = _find_key(v, key)
            if found is not None:
                return found
    elif isinstance(node, list):
        for v in node:
            found = _find_key(v, key)
            if found is not None:
                return found
    return None


def parse_device_details(details: Any) -> dict[str, str]:
    """Model, product type and OS of `devicectl device info details --json-output`. A value that is
    absent is "unknown"; nothing is assumed."""
    return {
        "model": str(_find_key(details, "marketingName") or "unknown"),
        "product_type": str(_find_key(details, "productType") or "unknown"),
        "os_version": str(_find_key(details, "osVersionNumber") or "unknown"),
    }


def read_device_facts(udid: str) -> dict[str, str]:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "details.json"
        subprocess.run(
            ["xcrun", "devicectl", "device", "info", "details", "--device", udid, "--json-output", str(out)],
            capture_output=True,
            text=True,
            check=False,
        )
        try:
            details = json.loads(out.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            details = {}
    return parse_device_details(details)


def load_rust_build_info(summary_path: Path | None = None) -> dict[str, Any]:
    """What `benchmark build rust-ios` recorded about the installed apps: baseline, full SHA,
    dirtiness and XCFramework profile. Runs take their labels from here, not from the current HEAD,
    which may have moved since the build. `summary_path` defaults to BUILD_SUMMARY_PATH as it is
    when called."""
    summary_path = summary_path or BUILD_SUMMARY_PATH
    if not summary_path.is_file():
        raise RuntimeError(f"{summary_path} not found: build the Rust apps with `benchmark build rust-ios` first.")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    for key in ("baseline_id", "git", "xcframework"):
        if key not in summary:
            raise RuntimeError(f"{summary_path} has no '{key}': it predates provenance recording; rebuild the Rust apps.")
    if summary["baseline_id"] is None:
        raise RuntimeError(f"{summary_path}: the build's HEAD is not a registered baseline; rebuild with --baseline-id or --candidate.")
    return summary


VERIFIED_XCFRAMEWORK = ("built", "stamp-verified")


RUST_BENCH_APP = "WGPU3DBench"
RUST_SHELL_APP = "WGPU3DBenchShell"


def rust_app_fingerprint(summary: dict[str, Any], app: str = RUST_BENCH_APP) -> str | None:
    """`app_fingerprint` of one Release app of a Rust build summary (`build_rust_ios`), or None for
    a summary that predates app fingerprints."""
    for entry in summary.get("builds") or []:
        if isinstance(entry, dict) and entry.get("scheme") == app:
            return entry.get("app_fingerprint")
    return None


def rust_app_mismatch(summary: dict[str, Any], app: str, app_path: Path) -> str | None:
    """Why the app at `app_path` is not the one the build summary records; None if it is."""
    expected = rust_app_fingerprint(summary, app)
    if expected is None:
        return f"the Rust build summary records no app fingerprint for {app}: it predates app fingerprints; rebuild with `benchmark build rust-ios`"
    actual = app_fingerprint(app_path)
    if actual is None:
        return f"{app_path.name} not found; build with `benchmark build rust-ios`"
    if actual != expected:
        return (
            f"{app_path.name} is not the app the build summary records (fingerprint {actual[:12]}, summary {expected[:12]}): "
            "it was rebuilt outside `benchmark build rust-ios`; rebuild with it"
        )
    return None


def rust_build_info(summary: dict[str, Any], app: str = RUST_BENCH_APP) -> dict[str, Any]:
    """The `build` block of a Rust run record, from the build summary. `provisional` (with reasons)
    when the XCFramework is not tied to the SHA or the baseline label was not verified; compare
    then caps the comparison at PROVISIONAL. Also the source of the gate's Rust build identity.
    `app_fingerprint` identifies the Release app that ran (and, for the gate, the one whose
    screenshots were captured)."""
    git = summary["git"]
    xcf = summary["xcframework"]
    provenance = xcf.get("provenance", "unrecorded")
    reasons = list(summary.get("provisional_reasons") or [])
    if provenance == "unrecorded":
        reasons.append("XCFramework provenance not recorded (build summary predates XCFramework stamps)")
    if not summary.get("baseline_registered") and not summary.get("engine_inputs_identical_to_baseline"):
        reasons.append("HEAD is not the registered baseline commit and its engine inputs were not checked against it")
    return {
        "git_sha": git["sha"],
        "git_dirty": git["engine_dirty"],
        "dirty_paths": git["engine_dirty_paths"],
        "suite_dirty": git["suite_dirty"],
        "baseline_registered": summary["baseline_registered"],
        "baseline_sha": summary.get("baseline_sha"),
        # suite-spec (official), local (gitignored registry) or candidate; absent in older summaries.
        "baseline_source": summary.get("baseline_source"),
        "xcframework_profile": xcf["profile"],
        "xcframework_profile_source": xcf["profile_source"],
        "xcframework_provenance": provenance,
        "xcframework_built_from_sha": xcf.get("built_from_sha"),
        "lto_check": xcf["lto_check"],
        "built_utc": summary.get("built_utc"),
        "app": app,
        "app_fingerprint": rust_app_fingerprint(summary, app),
        "provisional": bool(reasons),
        "provisional_reasons": reasons,
        **({"candidate": summary["candidate"]} if summary.get("candidate") else {}),
    }


def rust_engine_version(summary: dict[str, Any]) -> str:
    git = summary["git"]
    provenance = summary["xcframework"].get("provenance", "unrecorded")
    suffix = ("-dirty" if git["engine_dirty"] else "") + ("" if provenance in VERIFIED_XCFRAMEWORK else "-unverified")
    candidate = summary.get("candidate") or {}
    if candidate.get("engine_diff_sha256"):
        # Two candidates on one base differ by their engine diff.
        suffix += f"-candidate-{str(candidate['engine_diff_sha256'])[:12]}"
    return f"{summary.get('engine_crate_version', 'unknown')}-{git['sha'][:12]}{suffix}"


UNITY_SUMMARY_PATH = BUILDS_DIR / "unity-build-summary.json"
UNITY_DEFAULT_ENGINE_VERSION = "6000.7.0f1-urp17.7.0"
UNITY_BUILD_CONFIGURATION = "Release-IL2CPP-ARM64"


def unity_build_info(shell: bool, summary_path: Path | None = None, variant: str | None = None) -> dict[str, Any]:
    """Engine version, build configuration and `build` block of a Unity run, from the Unity build
    summary. `build.build_id` is the fingerprint of the built app (`build_unity_ios.app_fingerprint`),
    "unknown" for a summary that predates it; the visual-equivalence gate binds to it.
    `build.renderer_variant` is that of the app (`variant`, default forward); compare refuses a
    run whose variant is not its scene's (unity_variants.variant_problems)."""
    try:
        summary = json.loads((summary_path or UNITY_SUMMARY_PATH).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        summary = {}
    frozen = summary.get("frozen_config") or {}
    version = (
        f"{frozen['unity_version']}-urp{frozen['urp_version']}"
        if frozen.get("unity_version") and frozen.get("urp_version")
        else UNITY_DEFAULT_ENGINE_VERSION
    )
    name = "UnityBenchShell" if shell else "UnityBench"
    want = variant or unity_variants.FORWARD
    entry = next(
        (
            b
            for b in summary.get("builds") or []
            if isinstance(b, dict)
            and b.get("name") == name
            and (shell or unity_variants.entry_variant(b) == want)
        ),
        {},
    )
    return {
        "engine_version": version,
        "build_configuration": UNITY_BUILD_CONFIGURATION,
        "build": {
            "build_id": entry.get("app_fingerprint") or "unknown",
            "app": name,
            "built_utc": entry.get("built_utc") or summary.get("built_utc"),
            "renderer_variant": unity_variants.entry_variant(entry) if entry else want,
            "bundle_id": entry.get("bundle_id") or (UNITY_SHELL_BUNDLE_ID if shell else unity_variants.bundle_id(want)),
        },
    }


def run_rust_device(
    scenario: str,
    density: str = "default",
    mode: str = "bench",
    target_fps: int = 60,
    msaa: int = 4,
    warmup_s: float = 2.0,
    settle_s: float = 1.0,
    measure_s: float = 6.0,
    with_metal_trace: bool = False,
    with_time_profiler: bool = False,
    multi_engine_idle: bool = True,
    udid: str | None = None,
    trial: dict[str, Any] | None = None,
) -> dict[str, Any]:
    bundle_id = SHELL_BUNDLE_ID if scenario == "S00" else RUST_BUNDLE_ID
    app = RUST_SHELL_APP if scenario == "S00" else RUST_BENCH_APP
    summary = load_rust_build_info()
    return _run_device(
        engine="rust",
        baseline_id=summary["baseline_id"],
        engine_version=rust_engine_version(summary),
        build_configuration=f"Release-{summary['xcframework']['profile']}",
        bundle_id=bundle_id,
        process_name="WGPU3D",
        scenario=scenario,
        density=density,
        mode=mode,
        target_fps=target_fps,
        msaa=msaa,
        warmup_s=warmup_s,
        settle_s=settle_s,
        measure_s=measure_s,
        with_metal_trace=with_metal_trace,
        with_time_profiler=with_time_profiler,
        multi_engine_idle=multi_engine_idle,
        udid=udid,
        trial=trial,
        build_info=rust_build_info(summary, app),
    )


def run_unity_device(
    scenario: str,
    density: str = "default",
    mode: str = "bench",
    target_fps: int = 60,
    msaa: int = 4,
    warmup_s: float = 2.0,
    settle_s: float = 1.0,
    measure_s: float = 6.0,
    checkpoint_dwell_s: float = 0.2,
    with_metal_trace: bool = False,
    with_time_profiler: bool = False,
    udid: str | None = None,
    trial: dict[str, Any] | None = None,
    renderer_variant: str | None = None,
) -> dict[str, Any]:
    """A Unity run on the app of the renderer variant the scene requires (suite spec
    `unity_renderer`), or of `renderer_variant` (such a run is refused by compare if it is not the
    scene's). RuntimeError if that app was not built."""
    is_shell = scenario == "S00"
    variant = renderer_variant or unity_variants.required_variant(scenario, density)
    app_path = discover_unity_app(shell=is_shell, variant=None if is_shell else variant)
    if app_path is None and not is_shell and variant != unity_variants.FORWARD:
        raise RuntimeError(
            f"{scenario} {density} runs on the Unity {variant} app, which is not built: "
            f"`benchmark build unity-ios --renderer-variant {variant}`"
        )
    proc_name = _bundle_process_name(app_path, "WGPU3D")
    unity = unity_build_info(shell=is_shell, variant=None if is_shell else variant)
    if not is_shell:
        mismatch = bundle_id_mismatch(app_path, str(unity["build"]["bundle_id"]))
        if mismatch:
            raise RuntimeError(mismatch)
    return _run_device(
        engine="unity",
        baseline_id="U0",
        engine_version=unity["engine_version"],
        build_configuration=unity["build_configuration"],
        build_info=unity["build"],
        bundle_id=UNITY_SHELL_BUNDLE_ID if is_shell else str(unity["build"]["bundle_id"]),
        process_name=proc_name,
        scenario=scenario,
        density=density,
        mode=mode,
        target_fps=target_fps,
        msaa=msaa,
        warmup_s=warmup_s,
        settle_s=settle_s,
        measure_s=measure_s,
        checkpoint_dwell_s=checkpoint_dwell_s,
        with_metal_trace=with_metal_trace,
        with_time_profiler=with_time_profiler,
        multi_engine_idle=False,
        udid=udid,
        trial=trial,
    )



# ---------------------------------------------------------------------------------------------
# Stale installs. An app or UI-test runner left on the device by another build (e.g. the runner of
# a Debug `xcodebuild test`) makes `xcodebuild test-without-building` time out "while enabling
# automation mode". devicectl cannot report what build an installed app is, so the suite keeps a
# ledger of what it installed (bundle id -> app fingerprint, per device; the device is stored as a
# hash, not its id). Before `capture-checkpoints` and `deploy`, every one of the suite's own
# bundle ids that is installed but not recorded as the current build's app is uninstalled, and
# what was removed is logged. Other bundle ids are never touched.

RUST_UITEST_RUNNER_APP = "WGPU3DBenchUITests-Runner"
RUST_UITEST_RUNNER_BUNDLE_ID = f"{RUST_BUNDLE_ID}.uitests.xctrunner"
OWN_BUNDLE_IDS = frozenset(
    {RUST_BUNDLE_ID, SHELL_BUNDLE_ID, UNITY_SHELL_BUNDLE_ID, RUST_UITEST_RUNNER_BUNDLE_ID} | unity_variants.all_bundle_ids()
)
INSTALL_LEDGER_PATH = BUILDS_DIR / "device-installs.json"
INSTALL_LEDGER_SCHEMA = "w3d-unity-ios/device-installs"


def install_target(destination: str | None) -> tuple[str, str] | None:
    """("device" | "simulator", udid) of an xcodebuild destination with an id, else None."""
    if not destination:
        return None
    fields = dict(part.split("=", 1) for part in destination.split(",") if "=" in part)
    udid = fields.get("id")
    if not udid:
        return None
    return ("simulator" if "Simulator" in fields.get("platform", "") else "device", udid)


def _ledger_key(kind: str, udid: str) -> str:
    return f"{kind}-{hashlib.sha256(udid.encode('utf-8')).hexdigest()[:16]}"


def load_install_ledger(ledger_path: Path | None = None) -> dict[str, Any]:
    path = ledger_path or INSTALL_LEDGER_PATH
    try:
        ledger = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        ledger = {}
    if not isinstance(ledger, dict) or ledger.get("schema") != INSTALL_LEDGER_SCHEMA:
        ledger = {"schema": INSTALL_LEDGER_SCHEMA, "targets": {}}
    return ledger


def _write_install_ledger(ledger: dict[str, Any], ledger_path: Path | None) -> None:
    path = ledger_path or INSTALL_LEDGER_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(ledger, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def record_installs(kind: str, udid: str, installed: dict[str, str | None], ledger_path: Path | None = None) -> None:
    """Note in the ledger which build of each bundle id is now installed; None forgets the entry
    (its state is unknown, so the next check removes it)."""
    ledger = load_install_ledger(ledger_path)
    entries = ledger["targets"].setdefault(_ledger_key(kind, udid), {})
    now = datetime.now(timezone.utc).isoformat()
    for bundle_id, fingerprint in installed.items():
        if fingerprint:
            entries[bundle_id] = {"app_fingerprint": fingerprint, "installed_utc": now}
        else:
            entries.pop(bundle_id, None)
    _write_install_ledger(ledger, ledger_path)


def installed_bundle_ids(kind: str, udid: str, candidates: set[str], run: Any = None) -> set[str] | None:
    """Which of `candidates` are installed on the target; None if that cannot be read."""
    run = run or subprocess.run
    if kind == "simulator":
        found = set()
        for bundle_id in sorted(candidates):
            proc = run(["xcrun", "simctl", "get_app_container", udid, bundle_id], capture_output=True, text=True, check=False)
            if proc.returncode == 0:
                found.add(bundle_id)
        return found
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "apps.json"
        proc = run(
            ["xcrun", "devicectl", "device", "info", "apps", "--device", udid, "--json-output", str(out)],
            capture_output=True,
            text=True,
            check=False,
        )
        try:
            listing = json.loads(out.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
    if getattr(proc, "returncode", 1) != 0:
        return None
    return _bundle_identifiers(listing) & candidates


def _bundle_identifiers(node: Any) -> set[str]:
    """Every `bundleIdentifier` in a devicectl JSON tree (`result.apps[]`)."""
    found: set[str] = set()
    if isinstance(node, dict):
        if isinstance(node.get("bundleIdentifier"), str):
            found.add(node["bundleIdentifier"])
        for v in node.values():
            found |= _bundle_identifiers(v)
    elif isinstance(node, list):
        for v in node:
            found |= _bundle_identifiers(v)
    return found


def _uninstall(kind: str, udid: str, bundle_id: str, run: Any) -> tuple[bool, str]:
    if bundle_id not in OWN_BUNDLE_IDS:
        raise ValueError(f"refusing to uninstall {bundle_id}: not one of the suite's bundle ids")
    cmd = (
        ["xcrun", "simctl", "uninstall", udid, bundle_id]
        if kind == "simulator"
        else ["xcrun", "devicectl", "device", "uninstall", "app", "--device", udid, bundle_id]
    )
    proc = run(cmd, capture_output=True, text=True, check=False)
    return proc.returncode == 0, ((proc.stderr or proc.stdout or "") if proc.returncode else "").strip()[:300]


def remove_stale_installs(
    kind: str,
    udid: str,
    expected: dict[str, str | None],
    run: Any = None,
    ledger_path: Path | None = None,
    log: Any = None,
    reinstall: set[str] | frozenset[str] = frozenset(),
) -> dict[str, Any]:
    """Uninstall each of `expected`'s bundle ids that is installed but not recorded in the ledger
    as the app with the expected fingerprint (None: no current build of it, so any install is
    stale). Only the suite's own bundle ids may be named. Bundle ids in `reinstall` are about to be
    installed over by the caller and are not uninstalled (listed under "replaced"). Returns
    `{"checked", "removed": [{bundle_id, reason}], "replaced": [...], "kept": [...], "failed": [...]}`
    (no device id), and logs each removal to stderr."""
    unknown = sorted(set(expected) - OWN_BUNDLE_IDS)
    if unknown:
        raise ValueError(f"not the suite's bundle ids: {unknown}")
    run = run or subprocess.run
    say = log or (lambda msg: print(msg, file=sys.stderr))
    report: dict[str, Any] = {"target": kind, "checked": False, "removed": [], "replaced": [], "kept": [], "failed": []}
    installed = installed_bundle_ids(kind, udid, set(expected), run=run)
    if installed is None:
        say(f"WARNING: cannot list the apps installed on the {kind}; stale installs not checked")
        return report
    report["checked"] = True
    entries = load_install_ledger(ledger_path)["targets"].get(_ledger_key(kind, udid), {})
    forget: dict[str, str | None] = {}
    for bundle_id in sorted(installed):
        want = expected[bundle_id]
        have = (entries.get(bundle_id) or {}).get("app_fingerprint")
        if want and have == want:
            report["kept"].append(bundle_id)
            continue
        if not have:
            reason = "installed by something other than this suite's tooling (build unknown)"
        elif not want:
            reason = f"installed build {have[:12]}; the current build has no such app"
        else:
            reason = f"installed build {have[:12]} is not the current build {want[:12]}"
        if bundle_id in reinstall:
            report["replaced"].append({"bundle_id": bundle_id, "reason": reason})
            say(f"Installing over {bundle_id} on the {kind} (not uninstalled): {reason}")
            continue
        ok, err = _uninstall(kind, udid, bundle_id, run)
        if ok:
            report["removed"].append({"bundle_id": bundle_id, "reason": reason})
            say(f"Removed stale install {bundle_id} from the {kind}: {reason}")
            forget[bundle_id] = None
        else:
            report["failed"].append({"bundle_id": bundle_id, "reason": reason, "error": err})
            say(f"WARNING: could not uninstall stale {bundle_id} from the {kind} ({reason}): {err}")
    if forget:
        record_installs(kind, udid, forget, ledger_path=ledger_path)
    return report


# ---------------------------------------------------------------------------------------------
# Rust checkpoint screenshots, captured by the measured Release app. `benchmark build rust-ios`
# builds the WGPU3DBench scheme for testing in Release (app + UI-test runner + .xctestrun); this
# runs the UI tests without building against that app, after checking that it is the app the build
# summary records, and writes a capture record the visual-equivalence gate binds to.
#
# The capture directory is cleared first, the UI tests write into a staging directory, and the
# screenshots are moved into `screenshots/` only if the capture passed: the tests exited 0, the app
# did not change, every gated checkpoint has exactly one screenshot and the app reported each one
# held while it was taken (`image_compare.checkpoint_index_problems`). A failed capture leaves no
# screenshots and a `capture.json` with status FAIL, which `validate-images` refuses.

CAPTURE_RECORD_SCHEMA = "w3d-unity-ios/rust-checkpoint-capture"
# The default: the app reads back the drawable it rendered each checkpoint into, as Unity reads
# its back buffer (`capture_rust_checkpoints_in_app`). The UI tests' whole-screen screenshots
# (`capture_rust_checkpoints`) are a fallback for diagnosis: they also show system overlays, and a
# gate refuses to compare them with Unity's back buffer (image_compare.capture_kind_problems).
IN_APP_CAPTURE_METHOD = RUST_CAPTURE_IN_APP
XCUITEST_CAPTURE_METHOD = RUST_CAPTURE_XCUITEST
CAPTURE_METHOD = IN_APP_CAPTURE_METHOD


def xctestrun_ui_target(xctestrun: Path) -> str | None:
    """The app the UI tests of an .xctestrun drive (`UITargetAppPath`, or `TestHostPath`)."""
    try:
        with xctestrun.open("rb") as fh:
            plist = plistlib.load(fh)
    except (OSError, plistlib.InvalidFileException):
        return None
    targets: list[dict[str, Any]] = []
    for cfg in plist.get("TestConfigurations") or []:
        targets.extend(t for t in cfg.get("TestTargets") or [] if isinstance(t, dict))
    targets.extend(v for k, v in plist.items() if isinstance(v, dict) and k != "__xctestrun_metadata__")
    for t in targets:
        path = t.get("UITargetAppPath") or t.get("TestHostPath")
        if path:
            return str(path)
    return None


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def clear_capture_dir(out_dir: Path) -> None:
    """Remove a previous capture's screenshots, result bundle, record and staging leftovers."""
    for name in ("screenshots", "BenchUITests.xcresult", "capture.json"):
        path = out_dir / name
        if path.is_dir():
            shutil.rmtree(path)
        elif path.exists():
            path.unlink()
    for leftover in out_dir.glob(".staging-*"):
        shutil.rmtree(leftover, ignore_errors=True)


def capture_rust_checkpoints(
    out_dir: Path,
    destination: str | None = None,
    derived: Path = BUILDS_DIR / "DerivedData",
    configuration: str = "Release",
    sdk: str = "iphoneos",
    summary_path: Path | None = None,
    runner: Any = subprocess.run,
    gate_scenes: dict[str, Any] | None = None,
    exporter: Any = None,
    device_tool: Any = None,
    ledger_path: Path | None = None,
) -> dict[str, Any]:
    """Fallback capture (`capture-checkpoints --method xcuitest`): run CheckpointCaptureUITests
    against the Release app of the current Rust build and write `out_dir/capture.json` (also
    returned) and, if the capture passed, `out_dir/screenshots`. Its screenshots are of the whole
    screen (`method_kind` screen): the gate refuses to compare them with Unity's back buffer.

    Raises RuntimeError, before touching `out_dir` or running anything, if the app on disk is not
    the one the build summary records or the .xctestrun drives another app. Otherwise the previous
    capture is cleared, stale installs of the app and runner are removed (`remove_stale_installs`),
    and the record says PASS or FAIL (`problems`). `app_fingerprint` is None if the app changed
    while the tests ran. `gate_scenes` is `visual_equivalence.scenes` of the suite spec; `exporter`
    (default `image_compare.export_xcresult_capture`) exports the screenshots and the checkpoint
    indices the app reported."""
    summary = load_rust_build_info(summary_path or BUILD_SUMMARY_PATH)
    expected = rust_app_fingerprint(summary, RUST_BENCH_APP)
    products = derived / "Build" / "Products"
    app_path = products / f"{configuration}-{sdk}" / f"{RUST_BENCH_APP}.app"
    runner_app = products / f"{configuration}-{sdk}" / f"{RUST_UITEST_RUNNER_APP}.app"
    if expected is None:
        raise RuntimeError("the Rust build summary records no app fingerprint (it predates them); rebuild with `benchmark build rust-ios`")
    before = app_fingerprint(app_path)
    if before != expected:
        raise RuntimeError(
            f"{app_path.name} ({configuration}-{sdk}) is not the app the build summary records "
            f"({(before or 'missing')[:12]} vs {expected[:12]}); rebuild with `benchmark build rust-ios`"
        )
    runs = sorted(products.glob(f"{RUST_BENCH_APP}_{sdk}*.xctestrun"), key=lambda q: q.stat().st_mtime)
    if not runs:
        raise RuntimeError(f"no {RUST_BENCH_APP}_{sdk}*.xctestrun in {products}: the build predates building for testing; rebuild")
    xctestrun = runs[-1]
    ui_target = xctestrun_ui_target(xctestrun) or ""
    if not ui_target.endswith(f"{configuration}-{sdk}/{RUST_BENCH_APP}.app"):
        raise RuntimeError(f"{xctestrun.name} drives {ui_target or 'an unknown app'}, not the {configuration} {RUST_BENCH_APP}.app")
    if destination is None:
        udid = discover_available_device_udid()
        if not udid:
            raise RuntimeError("No available paired physical iOS device found via devicectl.")
        destination = f"platform=iOS,id={udid}"

    out_dir.mkdir(parents=True, exist_ok=True)
    clear_capture_dir(out_dir)
    staging = out_dir / f".staging-{uuid.uuid4().hex[:8]}"
    staging.mkdir()
    xcresult = out_dir / "BenchUITests.xcresult"
    runner_fp = app_fingerprint(runner_app)
    target = install_target(destination)
    if target is not None:
        stale = remove_stale_installs(
            target[0], target[1], {RUST_BUNDLE_ID: before, RUST_UITEST_RUNNER_BUNDLE_ID: runner_fp}, run=device_tool, ledger_path=ledger_path
        )
    else:
        stale = {"target": None, "checked": False, "removed": [], "kept": [], "failed": []}
        print("WARNING: the destination names no device id; stale installs not checked", file=sys.stderr)

    started = datetime.now(timezone.utc).isoformat()
    proc = runner(
        ["xcodebuild", "test-without-building", "-xctestrun", str(xctestrun), "-destination", destination, "-resultBundlePath", str(staging / xcresult.name)],
        check=False,
    )
    returncode = getattr(proc, "returncode", None)
    after = app_fingerprint(app_path)
    if target is not None:
        # The tests installed this build's app and runner; after a failure their state is unknown.
        ok = returncode == 0
        record_installs(target[0], target[1], {RUST_BUNDLE_ID: before if ok else None, RUST_UITEST_RUNNER_BUNDLE_ID: runner_fp if ok else None}, ledger_path=ledger_path)

    problems: list[str] = []
    if returncode != 0:
        problems.append(f"the UI tests exited {returncode}")
    if after != before:
        problems.append("the app under test changed while the UI tests ran")
    names: list[str] = []
    indices: dict[str, Any] = {}
    staged_shots = staging / "screenshots"
    if (staging / xcresult.name).exists():
        try:
            names, indices = (exporter or export_xcresult_capture)(staging / xcresult.name, staged_shots, staging / "export")
        except (RuntimeError, OSError, json.JSONDecodeError) as exc:
            problems.append(f"cannot export the result bundle: {exc}")
        os.replace(staging / xcresult.name, xcresult)
    else:
        problems.append("the UI tests wrote no result bundle")
    scenes = gate_scenes or {}
    expected_count = sum(int(e["checkpoints"]) for e in scenes.values())
    if not problems:
        problems.extend(checkpoint_index_problems(scenes, names, indices))
        if len(names) != expected_count:
            problems.append(f"{len(names)} screenshots exported, expected {expected_count}")

    def rel(path: Path) -> str:
        return str(path.relative_to(REPO_ROOT)) if path.is_relative_to(REPO_ROOT) else path.name

    shots: list[dict[str, Any]] = []
    if not problems:
        os.replace(staged_shots, out_dir / "screenshots")
        reported = {
            (key, int(s.get("expected", 0))): s.get("reported_before")
            for key, rec in indices.items()
            for s in (rec.get("shots") or [])
            if isinstance(s, dict)
        }
        for name in names:
            scene, density, cp = (name[:-4].rsplit("_", 2)[0], name[:-4].rsplit("_", 2)[1], int(name[-6:-4]))
            shots.append(
                {
                    "file": name,
                    "scene": scene,
                    "density": density,
                    "checkpoint": cp,
                    "reported_checkpoint": reported.get((f"{scene}_{density}", cp)),
                    "sha256": _sha256_file(out_dir / "screenshots" / name),
                }
            )
    shutil.rmtree(staging, ignore_errors=True)
    record = {
        "schema": CAPTURE_RECORD_SCHEMA,
        "status": "PASS" if not problems else "FAIL",
        "problems": problems,
        "method": XCUITEST_CAPTURE_METHOD,
        "method_kind": capture_method_kind(XCUITEST_CAPTURE_METHOD),
        "configuration": configuration,
        "sdk": sdk,
        "app": RUST_BENCH_APP,
        "bundle_id": RUST_BUNDLE_ID,
        # The app under test, checked before and after the tests; None if it changed meanwhile.
        "app_fingerprint": after if after == before else None,
        "app_fingerprint_before": before,
        "app_fingerprint_after": after,
        "runner_fingerprint": runner_fp,
        "baseline_id": summary.get("baseline_id"),
        "git_sha": (summary.get("git") or {}).get("sha"),
        "xctestrun": rel(xctestrun),
        "xcresult": rel(xcresult),
        "destination_platform": destination.split(",")[0],
        "started_utc": started,
        "returncode": returncode,
        "stale_installs": stale,
        "expected_screenshots": expected_count,
        # Each screenshot with the checkpoint the app reported held while it was taken; empty
        # unless the capture passed.
        "screenshots": shots,
    }
    (out_dir / "capture.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


# In-app capture. The app (`--mode checkpoints --capture-frames`) steps through the checkpoints
# like Unity's: it applies a pose, waits until 3 frames were presented with it, then reads back the
# drawable the engine rendered the next frame into (a native Metal hook blits it into a buffer;
# BenchApp/DrawableCapture.swift) and writes `bench-runs/<run id>/screenshots/<scene>_<density>_CPnn.png`
# in its container, with a record of every shot in its DONE payload (`checkpoint_capture`). Nothing
# outside the app's own frame is in the image: no status bar, home indicator or system overlay.

IN_APP_CAPTURE_DWELL_S = 0.25  # as Unity's checkpoint dwell (capped at 0.25 s in BenchRunner.cs)
IN_APP_CAPTURE_TIMEOUT_S = 180.0


def _install_app(kind: str, udid: str, app_path: Path, run: Any) -> None:
    cmd = (
        ["xcrun", "simctl", "install", udid, str(app_path)]
        if kind == "simulator"
        else ["xcrun", "devicectl", "device", "install", "app", "--device", udid, str(app_path)]
    )
    proc = run(cmd, capture_output=True, text=True, check=False)
    if getattr(proc, "returncode", 1) != 0:
        raise RuntimeError(f"cannot install {app_path.name} on the {kind}: {((proc.stderr or proc.stdout or '') if proc else '').strip()[:300]}")


def _pull_run_dir(kind: str, udid: str, run_id: str, dest: Path, run: Any) -> None:
    """Copy the app container's `Documents/bench-runs/<run_id>` to `dest` (devicectl or simctl)."""
    if kind == "simulator":
        proc = run(["xcrun", "simctl", "get_app_container", udid, RUST_BUNDLE_ID, "data"], capture_output=True, text=True, check=False)
        container = Path((proc.stdout or "").strip()) if getattr(proc, "returncode", 1) == 0 else None
        src = container / "Documents" / "bench-runs" / run_id if container else None
        if src is not None and src.is_dir():
            shutil.copytree(src, dest, dirs_exist_ok=True)
        return
    dest.mkdir(parents=True, exist_ok=True)
    run(
        [
            "xcrun", "devicectl", "device", "copy", "from", "--device", udid,
            "--domain-type", "appDataContainer", "--domain-identifier", RUST_BUNDLE_ID,
            "--source", f"Documents/bench-runs/{run_id}", "--destination", str(dest),
        ],
        capture_output=True, text=True, check=False,
    )


def _done_payload(text: str) -> dict[str, Any]:
    for line in text.splitlines():
        if DONE_MARKER in line:
            try:
                payload = json.loads(line.split(DONE_MARKER, 1)[1].strip())
            except json.JSONDecodeError:
                continue
            if isinstance(payload, dict):
                return payload
    return {}


def in_app_shot_problems(scene: str, density: str, capture: Any, shots_dir: Path) -> list[str]:
    """Why one scene's in-app capture record (`checkpoint_capture` of the app's DONE payload) does
    not match the PNGs it wrote; empty if it does: the in-app method, one record per PNG with the
    PNG's SHA-256, and one frame size for all."""
    if not isinstance(capture, dict) or not isinstance(capture.get("shots"), list):
        return [f"{scene} {density}: the app reported no in-app capture (an app that predates --capture-frames?)"]
    problems: list[str] = []
    if capture.get("method") != IN_APP_CAPTURE_METHOD:
        problems.append(f"{scene} {density}: the app captured with {capture.get('method')!r}, not {IN_APP_CAPTURE_METHOD}")
    on_disk = {p.name: p for p in shots_dir.glob(f"{scene}_{density}_CP*.png")} if shots_dir.is_dir() else {}
    listed = {str(s.get("file")): s for s in capture["shots"] if isinstance(s, dict)}
    for name in sorted(set(on_disk) ^ set(listed)):
        problems.append(f"{scene} {density}: {name} is {'not in the app record' if name in on_disk else 'missing'}")
    for name in sorted(set(on_disk) & set(listed)):
        if _sha256_file(on_disk[name]) != listed[name].get("sha256"):
            problems.append(f"{scene} {density}: {name} differs from the file the app wrote (SHA-256)")
    sizes = sorted({(s.get("width"), s.get("height")) for s in listed.values()})
    if len(sizes) > 1:
        problems.append(f"{scene} {density}: shots of different sizes {sizes}")
    return problems


def capture_rust_checkpoints_in_app(
    out_dir: Path,
    destination: str | None = None,
    derived: Path = BUILDS_DIR / "DerivedData",
    configuration: str = "Release",
    sdk: str = "iphoneos",
    summary_path: Path | None = None,
    gate_scenes: dict[str, Any] | None = None,
    device_tool: Any = None,
    launcher: Any = None,
    ledger_path: Path | None = None,
    dwell_s: float = IN_APP_CAPTURE_DWELL_S,
    timeout_s: float = IN_APP_CAPTURE_TIMEOUT_S,
) -> dict[str, Any]:
    """Capture the gated checkpoints in the Release app of the current Rust build, from its own
    rendered frames, and write `out_dir/capture.json` (also returned) and, if the capture passed,
    `out_dir/screenshots` (same layout and checks as `capture_rust_checkpoints`).

    RuntimeError, before touching `out_dir`, if the app on disk is not the build summary's. Then
    the previous capture is cleared, a stale install is removed and this app installed, and for
    each gated scene the app is launched with `--mode checkpoints --capture-frames`; its PNGs and
    record are pulled from its container. The capture passes only if every launch reported PASS,
    every gated checkpoint has exactly one PNG taken while the app held it
    (`checkpoint_index_problems`), the PNGs are the bytes the app recorded, and the app did not
    change meanwhile. `device_tool` runs devicectl/simctl; `launcher` is `_launch_with_console`."""
    summary = load_rust_build_info(summary_path or BUILD_SUMMARY_PATH)
    expected = rust_app_fingerprint(summary, RUST_BENCH_APP)
    app_path = derived / "Build" / "Products" / f"{configuration}-{sdk}" / f"{RUST_BENCH_APP}.app"
    if expected is None:
        raise RuntimeError("the Rust build summary records no app fingerprint (it predates them); rebuild with `benchmark build rust-ios`")
    before = app_fingerprint(app_path)
    if before != expected:
        raise RuntimeError(
            f"{app_path.name} ({configuration}-{sdk}) is not the app the build summary records "
            f"({(before or 'missing')[:12]} vs {expected[:12]}); rebuild with `benchmark build rust-ios`"
        )
    if destination is None:
        if sdk != "iphoneos":
            raise RuntimeError("a simulator capture needs --destination 'platform=iOS Simulator,id=<simulator UDID>'")
        udid = discover_available_device_udid()
        if not udid:
            raise RuntimeError("No available paired physical iOS device found via devicectl.")
        destination = f"platform=iOS,id={udid}"
    target = install_target(destination)
    if target is None:
        raise RuntimeError(f"the destination {destination.split(',')[0]} names no device id; the in-app capture launches the app itself and needs one")
    kind, udid = target
    run = device_tool or subprocess.run
    launch = launcher or _launch_with_console

    out_dir.mkdir(parents=True, exist_ok=True)
    clear_capture_dir(out_dir)
    staging = out_dir / f".staging-{uuid.uuid4().hex[:8]}"
    staged_shots = staging / "screenshots"
    staged_shots.mkdir(parents=True)
    started = datetime.now(timezone.utc).isoformat()
    problems: list[str] = []
    stale = remove_stale_installs(kind, udid, {RUST_BUNDLE_ID: before}, run=run, ledger_path=ledger_path)
    if RUST_BUNDLE_ID not in stale.get("kept", []):
        try:
            _install_app(kind, udid, app_path, run)
            record_installs(kind, udid, {RUST_BUNDLE_ID: before}, ledger_path=ledger_path)
        except RuntimeError as exc:
            problems.append(str(exc))

    scenes = gate_scenes or {}
    names: list[str] = []
    indices: dict[str, Any] = {}
    launches: list[dict[str, Any]] = []
    frame_info: dict[str, Any] = {}
    for scene, entry in ([] if problems else sorted(scenes.items())):
        density = str(entry["density"])
        run_id = f"checkpoints-{scene}-{density}-{uuid.uuid4().hex[:6]}"
        args = [
            "--scene", scene, "--density", density, "--mode", "checkpoints", "--capture-frames",
            "--checkpoint-dwell", str(dwell_s), "--run-id", run_id,
        ]
        if kind == "simulator":
            cmd = ["xcrun", "simctl", "launch", "--console-pty", "--terminate-running-process", udid, RUST_BUNDLE_ID, *args]
            output, returncode = launch(cmd, timeout_s)
            attempts = [{"attempt": 1, "returncode": returncode, "outcome": "launched" if DONE_MARKER in output else "failed"}]
            run(["xcrun", "simctl", "terminate", udid, RUST_BUNDLE_ID], capture_output=True, text=True, check=False)
        else:
            cmd = ["xcrun", "devicectl", "device", "process", "launch", "--terminate-existing", "--console", "--device", udid, RUST_BUNDLE_ID, *args]
            output, attempts = launch_with_retry(cmd, timeout_s, log_dir=staging / "logs", launcher=launch)
        pulled = staging / run_id
        _pull_run_dir(kind, udid, run_id, pulled, run)
        payload = {}
        if (pulled / "measurements.json").is_file():
            try:
                payload = json.loads((pulled / "measurements.json").read_text(encoding="utf-8-sig"))
            except json.JSONDecodeError:
                payload = {}
        payload = payload or _done_payload(output)
        capture = (payload.get("metrics") or {}).get("checkpoint_capture") if payload else None
        launches.append({"scene": scene, "density": density, "run_id": run_id, "status": payload.get("status", "NO_PAYLOAD"), "launch_attempts": attempts})
        if payload.get("status") != "PASS":
            why = "; ".join(str(e) for e in payload.get("errors") or []) or "no DONE payload"
            problems.append(f"{scene} {density}: the app reported {payload.get('status', 'nothing')} ({why})")
            continue
        problems.extend(in_app_shot_problems(scene, density, capture, pulled / "screenshots"))
        for png in sorted((pulled / "screenshots").glob(f"{scene}_{density}_CP*.png")):
            shutil.copyfile(png, staged_shots / png.name)
            names.append(png.name)
        shots = [s for s in (capture or {}).get("shots") or [] if isinstance(s, dict)]
        indices[f"{scene}_{density}"] = {
            "scene": scene, "density": density, "count": int(entry["checkpoints"]),
            "shots": [{k: s.get(k) for k in ("expected", "reported_before", "reported_after")} for s in shots],
        }
        frame_info[f"{scene}_{density}"] = {
            k: (capture or {}).get(k) for k in ("pixel_format", "framebuffer_only_overridden", "completion_evidence")
        } | {"shots": [{k: s.get(k) for k in ("file", "checkpoint", "frame_index", "width", "height", "presented_at_request", "presented_at_capture")} for s in shots]}
    after = app_fingerprint(app_path)
    if after != before:
        problems.append("the app under test changed while the checkpoints were captured")
    expected_count = sum(int(e["checkpoints"]) for e in scenes.values())
    names = sorted(names)
    if not problems:
        problems.extend(checkpoint_index_problems(scenes, names, indices))
        if len(names) != expected_count:
            problems.append(f"{len(names)} screenshots captured, expected {expected_count}")

    shots_out: list[dict[str, Any]] = []
    if not problems:
        os.replace(staged_shots, out_dir / "screenshots")
        reported = {
            (key, int(s.get("expected", 0))): s.get("reported_before")
            for key, rec in indices.items()
            for s in (rec.get("shots") or [])
        }
        for name in names:
            scene, density, cp = (name[:-4].rsplit("_", 2)[0], name[:-4].rsplit("_", 2)[1], int(name[-6:-4]))
            shots_out.append({
                "file": name, "scene": scene, "density": density, "checkpoint": cp,
                "reported_checkpoint": reported.get((f"{scene}_{density}", cp)),
                "sha256": _sha256_file(out_dir / "screenshots" / name),
            })
    shutil.rmtree(staging, ignore_errors=True)
    record = {
        "schema": CAPTURE_RECORD_SCHEMA,
        "status": "PASS" if not problems else "FAIL",
        "problems": problems,
        "method": IN_APP_CAPTURE_METHOD,
        "method_kind": CAPTURE_KIND_IN_APP,
        "configuration": configuration,
        "sdk": sdk,
        "app": RUST_BENCH_APP,
        "bundle_id": RUST_BUNDLE_ID,
        "app_fingerprint": after if after == before else None,
        "app_fingerprint_before": before,
        "app_fingerprint_after": after,
        "runner_fingerprint": None,
        "baseline_id": summary.get("baseline_id"),
        "git_sha": (summary.get("git") or {}).get("sha"),
        "destination_platform": destination.split(",")[0],
        "started_utc": started,
        "returncode": 0 if not problems else 1,
        "stale_installs": stale,
        "launches": launches,
        "frames": frame_info,
        "expected_screenshots": expected_count,
        "screenshots": shots_out,
    }
    (out_dir / "capture.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def capture_record_problems(record: dict[str, Any], shots_dir: Path) -> list[str]:
    """Why a capture record and the screenshots next to it are not a valid Rust capture; empty if
    they are. A failed capture (status FAIL, or a non-zero exit of the UI tests) is refused. A
    record that lists its screenshots must match the PNGs in `shots_dir` exactly (no stale or
    missing files, same bytes). Records that predate the status are accepted as they are."""
    problems: list[str] = []
    status = record.get("status")
    if status is not None and status != "PASS":
        why = "; ".join(record.get("problems") or []) or "no reason recorded"
        problems.append(f"the Rust capture failed ({why}); re-run `benchmark capture-checkpoints`")
    elif record.get("returncode") not in (0, None):
        problems.append(f"the Rust capture's UI tests exited {record.get('returncode')}")
    listed = record.get("screenshots")
    if status is not None and isinstance(listed, list) and not problems:
        on_disk = {p.name: p for p in shots_dir.glob("*.png")} if shots_dir.is_dir() else {}
        want = {str(s.get("file")): s.get("sha256") for s in listed if isinstance(s, dict)}
        extra = sorted(set(on_disk) - set(want))
        missing = sorted(set(want) - set(on_disk))
        changed = sorted(n for n in set(want) & set(on_disk) if _sha256_file(on_disk[n]) != want[n])
        if extra:
            problems.append(f"screenshots not from this capture: {', '.join(extra)}")
        if missing:
            problems.append(f"screenshots of this capture missing: {', '.join(missing)}")
        if changed:
            problems.append(f"screenshots changed since the capture: {', '.join(changed)}")
    return problems


def load_capture_record(path: Path) -> dict[str, Any] | None:
    """A capture record written by `capture_rust_checkpoints`, or None if there is none."""
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return record if isinstance(record, dict) and record.get("schema") == CAPTURE_RECORD_SCHEMA else None


def main() -> int:
    parser = argparse.ArgumentParser(description="Run iOS benchmark app on connected physical device.")
    parser.add_argument("--engine", choices=["rust", "unity"], default="rust")
    parser.add_argument("--scene", default="S09")
    parser.add_argument("--density", default="1x")
    parser.add_argument("--mode", default="bench")
    parser.add_argument("--target-fps", type=int, default=60)
    parser.add_argument("--msaa", type=int, default=4)
    parser.add_argument("--warmup", type=float, default=2.0)
    parser.add_argument("--settle", type=float, default=1.0)
    parser.add_argument("--measure", type=float, default=6.0)
    parser.add_argument("--metal-trace", action="store_true")
    parser.add_argument("--time-profiler", action="store_true")
    args = parser.parse_args()
    fn = run_unity_device if args.engine == "unity" else run_rust_device
    rec = fn(
        scenario=args.scene,
        density=args.density,
        mode=args.mode,
        target_fps=args.target_fps,
        msaa=args.msaa,
        warmup_s=args.warmup,
        settle_s=args.settle,
        measure_s=args.measure,
        with_metal_trace=args.metal_trace,
        with_time_profiler=args.time_profiler,
    )
    print(json.dumps(rec, indent=2))
    return record_exit_code([rec])


if __name__ == "__main__":
    raise SystemExit(main())
