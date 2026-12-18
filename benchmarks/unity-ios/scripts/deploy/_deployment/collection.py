"""Collect run files, frame metrics and target provenance."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from ._compat import facade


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
    api = facade()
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
    quiet = [w for w in windows if w["label"] in api.IDLE_QUIET_WINDOWS] or [w for w in windows if w["label"] != "multi_engine_m2"]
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
    api = facade()
    if isinstance(node, dict):
        if key in node and not isinstance(node[key], (dict, list)):
            return node[key]
        for v in node.values():
            found = api._find_key(v, key)
            if found is not None:
                return found
    elif isinstance(node, list):
        for v in node:
            found = api._find_key(v, key)
            if found is not None:
                return found
    return None


def parse_device_details(details: Any) -> dict[str, str]:
    """Model, product type and OS of `devicectl device info details --json-output`. A value that is
    absent is "unknown"; nothing is assumed."""
    api = facade()
    return {
        "model": str(api._find_key(details, "marketingName") or "unknown"),
        "product_type": str(api._find_key(details, "productType") or "unknown"),
        "os_version": str(api._find_key(details, "osVersionNumber") or "unknown"),
    }


def read_device_facts(udid: str) -> dict[str, str]:
    api = facade()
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
    return api.parse_device_details(details)


def _pull_run_dir(kind: str, udid: str, run_id: str, dest: Path, run: Any) -> None:
    """Copy the app container's `Documents/bench-runs/<run_id>` to `dest` (devicectl or simctl)."""
    api = facade()
    if kind == "simulator":
        proc = run(["xcrun", "simctl", "get_app_container", udid, api.RUST_BUNDLE_ID, "data"], capture_output=True, text=True, check=False)
        container = Path((proc.stdout or "").strip()) if getattr(proc, "returncode", 1) == 0 else None
        src = container / "Documents" / "bench-runs" / run_id if container else None
        if src is not None and src.is_dir():
            shutil.copytree(src, dest, dirs_exist_ok=True)
        return
    copy_device_run(udid, api.RUST_BUNDLE_ID, run_id, dest, run)


def copy_device_run(udid: str, bundle_id: str, run_id: str, dest: Path, run: Any) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    run(
        [
            "xcrun", "devicectl", "device", "copy", "from", "--device", udid,
            "--domain-type", "appDataContainer", "--domain-identifier", bundle_id,
            "--source", f"Documents/bench-runs/{run_id}", "--destination", str(dest),
        ],
        capture_output=True,
        text=True,
        check=False,
    )


def collect_run_files(
    run_dir: Path, run_id: str, stdout_log: Path, target_fps: int
) -> tuple[dict[str, Any], dict[str, Any]]:
    api = facade()
    container_dest = run_dir / "device_container"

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

    interval_stats = api.analyze_frame_intervals(intervals_ms, target_fps=target_fps) if intervals_ms else {}
    app_metrics = done_payload.get("metrics", {})
    if interval_stats:
        app_metrics.setdefault("frame_interval_p50_ms", interval_stats.get("p50"))
        app_metrics.setdefault("frame_interval_p90_ms", interval_stats.get("p90"))
        app_metrics.setdefault("frame_interval_p95_ms", interval_stats.get("p95"))
        app_metrics.setdefault("frame_interval_p99_ms", interval_stats.get("p99"))
        app_metrics.setdefault("delivered_fps", interval_stats.get("delivered_fps"))
        app_metrics.setdefault("missed_deadline_rate", interval_stats.get("missed_rate"))
        app_metrics.setdefault("missed_deadlines", interval_stats.get("missed_deadlines"))
    return done_payload, app_metrics
