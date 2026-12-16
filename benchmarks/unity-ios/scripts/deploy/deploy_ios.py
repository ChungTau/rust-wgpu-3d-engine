"""Deploy and execute benchmark runs on physical iOS devices via `xcrun devicectl` and `xctrace`."""

from __future__ import annotations

import argparse
import json
import plistlib
import re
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

from build_rust_ios import BUILD_SUMMARY_PATH, discover_available_device_udid  # noqa: E402
from compare import SCHEMA_VERSION  # noqa: E402
from parse_xctrace import parse_metal_trace, parse_time_profile  # noqa: E402
from stats import analyze_frame_intervals  # noqa: E402

BENCH_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = BENCH_ROOT.parents[1]
OUT_ROOT = REPO_ROOT / "out" / "unity-ios-phase0"
BUILDS_DIR = OUT_ROOT / "builds"
MANIFESTS_DIR = OUT_ROOT / "manifests"
RUNS_DIR = OUT_ROOT / "runs"

RUST_BUNDLE_ID = "com.wgpu3d.bench.phase0.rust"
SHELL_BUNDLE_ID = "com.wgpu3d.bench.phase0.shell"
UNITY_BUNDLE_ID = "com.wgpu3d.bench.phase0.unity"
UNITY_SHELL_BUNDLE_ID = "com.wgpu3d.bench.phase0.unity.shell"


def make_run_id(engine: str, scenario: str, density: str) -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    short = uuid.uuid4().hex[:6]
    safe_density = re.sub(r"[^a-zA-Z0-9_-]", "", density)
    return f"{ts}-{engine}-{scenario}-{safe_density}-{short}"


def discover_unity_app(shell: bool = False) -> Path | None:
    derived_name = "DerivedData-unity-shell" if shell else "DerivedData-unity"
    products_dir = BUILDS_DIR / derived_name / "Build" / "Products" / "Release-iphoneos"
    if not products_dir.is_dir():
        return None
    apps = sorted(products_dir.glob("*.app"))
    return apps[0] if apps else None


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


def deploy_app(app_path: Path, udid: str | None = None) -> None:
    target = udid or discover_available_device_udid()
    if not target:
        raise RuntimeError("No available paired physical iOS device found via devicectl.")
    if not app_path.exists():
        raise FileNotFoundError(f"App bundle not found: {app_path}")
    subprocess.run(["xcrun", "devicectl", "device", "install", "app", "--device", target, str(app_path)], check=True)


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

    if with_metal_trace or with_time_profiler:
        template = "Metal System Trace" if with_metal_trace else "Time Profiler"
        trace_path = run_dir / "traces" / f"{template.lower().replace(' ', '-')}.trace"
        time_limit = int(warmup_s + settle_s + measure_s + 10)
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
        timeout_s = int(warmup_s + settle_s + measure_s + 45)
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        buf = bytearray()
        deadline = time.monotonic() + timeout_s
        if proc.stdout is not None:
            import os
            import select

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
                    if "W3D-PHASE0-DONE " in text_so_far:
                        time.sleep(0.5)
                        proc.terminate()
                        break
                    if "UnityException:" in text_so_far or "Unhandled Exception:" in text_so_far:
                        time.sleep(0.5)
                        proc.terminate()
                        break
                elif proc.poll() is not None:
                    break
        if proc.poll() is None:
            proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        stdout_log.write_text(buf.decode("utf-8", errors="replace"), encoding="utf-8")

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

    if trace_summary is not None:
        app_metrics["gpu_busy_total_ms"] = trace_summary.get("gpu_busy_total_ms")
        app_metrics["estimated_gpu_frames"] = trace_summary.get("estimated_gpu_frames")
        app_metrics["gpu_busy_per_frame_ms"] = trace_summary.get("gpu_busy_per_frame_ms")
        app_metrics["compute_per_frame_ms"] = trace_summary.get("compute_per_frame_ms")
        app_metrics["other_process_gpu_pct"] = trace_summary.get("other_process_gpu_pct")
        app_metrics["gpu_performance_states_ns"] = trace_summary.get("gpu_performance_states_ns")
        (run_dir / "traces" / "trace-summary.json").write_text(json.dumps(trace_summary, indent=2) + "\n", encoding="utf-8")

    warnings: list[str] = []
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


def load_rust_build_info(summary_path: Path = BUILD_SUMMARY_PATH) -> dict[str, Any]:
    """What `benchmark build rust-ios` recorded about the installed apps: baseline, full SHA,
    dirtiness and XCFramework profile. Runs take their labels from here, not from the current HEAD,
    which may have moved since the build."""
    if not summary_path.is_file():
        raise RuntimeError(f"{summary_path} not found: build the Rust apps with `benchmark build rust-ios` first.")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    for key in ("baseline_id", "git", "xcframework"):
        if key not in summary:
            raise RuntimeError(f"{summary_path} has no '{key}': it predates provenance recording; rebuild the Rust apps.")
    if summary["baseline_id"] is None:
        raise RuntimeError(f"{summary_path}: the build's HEAD is not a registered baseline; rebuild with --baseline-id.")
    return summary


VERIFIED_XCFRAMEWORK = ("built", "stamp-verified")


def rust_build_info(summary: dict[str, Any]) -> dict[str, Any]:
    """The `build` block of a Rust run record, from the build summary. `provisional` (with reasons)
    when the XCFramework is not tied to the SHA or the baseline label was not verified; compare
    then caps the comparison at PROVISIONAL. Also the source of the gate's Rust build identity."""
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
        "xcframework_profile": xcf["profile"],
        "xcframework_profile_source": xcf["profile_source"],
        "xcframework_provenance": provenance,
        "xcframework_built_from_sha": xcf.get("built_from_sha"),
        "lto_check": xcf["lto_check"],
        "built_utc": summary.get("built_utc"),
        "provisional": bool(reasons),
        "provisional_reasons": reasons,
    }


def rust_engine_version(summary: dict[str, Any]) -> str:
    git = summary["git"]
    provenance = summary["xcframework"].get("provenance", "unrecorded")
    suffix = ("-dirty" if git["engine_dirty"] else "") + ("" if provenance in VERIFIED_XCFRAMEWORK else "-unverified")
    return f"{summary.get('engine_crate_version', 'unknown')}-{git['sha'][:12]}{suffix}"


UNITY_SUMMARY_PATH = BUILDS_DIR / "unity-build-summary.json"
UNITY_DEFAULT_ENGINE_VERSION = "6000.7.0f1-urp17.7.0"
UNITY_BUILD_CONFIGURATION = "Release-IL2CPP-ARM64"


def unity_build_info(shell: bool, summary_path: Path = UNITY_SUMMARY_PATH) -> dict[str, Any]:
    """Engine version, build configuration and `build` block of a Unity run, from the Unity build
    summary. `build.build_id` is the fingerprint of the built app (`build_unity_ios.app_fingerprint`),
    "unknown" for a summary that predates it; the visual-equivalence gate binds to it."""
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        summary = {}
    frozen = summary.get("frozen_config") or {}
    version = (
        f"{frozen['unity_version']}-urp{frozen['urp_version']}"
        if frozen.get("unity_version") and frozen.get("urp_version")
        else UNITY_DEFAULT_ENGINE_VERSION
    )
    name = "UnityBenchShell" if shell else "UnityBench"
    entry = next((b for b in summary.get("builds") or [] if isinstance(b, dict) and b.get("name") == name), {})
    return {
        "engine_version": version,
        "build_configuration": UNITY_BUILD_CONFIGURATION,
        "build": {
            "build_id": entry.get("app_fingerprint") or "unknown",
            "app": name,
            "built_utc": summary.get("built_utc"),
            "renderer_variant": frozen.get("renderer_variant"),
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
        build_info=rust_build_info(summary),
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
) -> dict[str, Any]:
    is_shell = scenario == "S00"
    app_path = discover_unity_app(shell=is_shell)
    proc_name = _bundle_process_name(app_path, "WGPU3D")
    unity = unity_build_info(shell=is_shell)
    return _run_device(
        engine="unity",
        baseline_id="U0",
        engine_version=unity["engine_version"],
        build_configuration=unity["build_configuration"],
        build_info=unity["build"],
        bundle_id=UNITY_SHELL_BUNDLE_ID if is_shell else UNITY_BUNDLE_ID,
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
