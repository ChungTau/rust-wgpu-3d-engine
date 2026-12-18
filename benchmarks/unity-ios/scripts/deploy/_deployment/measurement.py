"""Run the Rust and Unity benchmarks and write measurement records."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from typing import Any

from ._compat import facade
from .collection import collect_run_files, copy_device_run
from .launch import device_launch_command


# Startup clock of records that predate the common process-start clock (or have none).
UNKNOWN_CLOCK = "unknown"


def make_run_id(engine: str, scenario: str, density: str) -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    short = uuid.uuid4().hex[:6]
    safe_density = re.sub(r"[^a-zA-Z0-9_-]", "", density)
    return f"{ts}-{engine}-{scenario}-{safe_density}-{short}"


def record_exit_code(records: list[dict[str, Any]]) -> int:
    """Exit code of a measuring command: 0 only if every record it wrote is PASS or PROVISIONAL
    (no records at all is a failure too)."""
    if not records:
        return 1
    return 0 if all(r.get("status") in {"PASS", "PROVISIONAL"} for r in records) else 1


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
    api = facade()
    target = udid or api.discover_available_device_udid()
    if not target:
        raise RuntimeError("No available physical iOS device found.")

    run_id = api.make_run_id(engine, scenario, density)
    run_dir = api.RUNS_DIR / run_id
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)
    (run_dir / "traces").mkdir(parents=True, exist_ok=True)
    (run_dir / "screenshots").mkdir(parents=True, exist_ok=True)

    manifest_key = f"{scenario}_{density}"
    manifest_path = api.MANIFESTS_DIR / manifest_key / "manifest.json"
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
    idle_extra_s = api.RUST_IDLE_SUITE_S if (engine == "rust" and mode == "idle") else 0.0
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
                trace_summary = api.parse_metal_trace(trace_path, process_substring=process_name, signpost_name=signpost_name)
            else:
                tp_summary = api.parse_time_profile(trace_path, signpost_name=signpost_name, process_substring=process_name)
                (run_dir / "traces" / "cpu-hotspots.json").write_text(json.dumps(tp_summary, indent=2) + "\n", encoding="utf-8")
    else:
        cmd = device_launch_command(target, bundle_id, launch_args)
        timeout_s = int(warmup_s + settle_s + measure_s + idle_extra_s + 45)
        output, launch_attempts = api.launch_with_retry(cmd, timeout_s, log_dir=run_dir / "logs")
        stdout_log.write_text(output, encoding="utf-8")

    container_dest = run_dir / "device_container"
    copy_device_run(target, bundle_id, run_id, container_dest, subprocess.run)
    done_payload, app_metrics = collect_run_files(run_dir, run_id, stdout_log, target_fps)

    warnings: list[str] = []
    if trace_summary is not None and mode == "idle":
        # Every idle window of the trace, not only the last: the Rust suite has several (static,
        # after camera stop, after upload, M2 probe), Unity one.
        idle_trace = api.idle_trace_metrics(trace_summary)
        app_metrics.update(idle_trace)
        disagreement = api.idle_trace_disagreement(engine, app_metrics, idle_trace)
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
        cpu_per_frame, cpu_warning = api.cpu_time_per_frame(tp_summary, app_metrics.get("presented_frames"))
        # None, never 0.0, when nothing was measured: compare then reports NOT_MEASURED.
        app_metrics["cpu_process_time_per_frame_ms"] = cpu_per_frame
        if cpu_per_frame is not None and tp_summary and tp_summary.get("render_thread_cpu_ms") is not None:
            app_metrics["cpu_render_thread_time_per_frame_ms"] = tp_summary["render_thread_cpu_ms"] / app_metrics["presented_frames"]
        if cpu_warning:
            warnings.append(cpu_warning)
            print(f"warning: {cpu_warning}", file=sys.stderr)

    device_facts = api.read_device_facts(target)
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
        loop = api.unity_variants.light_loop_problem((build_info or {}).get("renderer_variant"), done_payload.get("render_features"))
        if loop:
            status = "INVALID" if status in {"PASS", "PROVISIONAL"} else status
            errors.append(loop)
            print(f"ERROR: {loop}", file=sys.stderr)
    if device_facts["product_type"] == "unknown":
        # A run that cannot be tied to a device model is not comparable.
        status = "INVALID" if status in {"PASS", "PROVISIONAL"} else status
        errors.append("device product type unknown (devicectl info details gave none)")
    result_record = {
        "schema_version": api.SCHEMA_VERSION,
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
        "evidence_paths": [str(run_dir.relative_to(api.REPO_ROOT)) if run_dir.is_relative_to(api.REPO_ROOT) else str(run_dir)],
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
        result_record["startup_clock"] = done_payload.get("startup_clock") or {"source": api.UNKNOWN_CLOCK}
    if launch_attempts:
        result_record["launch_attempts"] = launch_attempts
    if warnings:
        result_record["warnings"] = warnings
    (run_dir / "measurements.json").write_text(json.dumps(result_record, indent=2) + "\n", encoding="utf-8")
    return result_record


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
    api = facade()
    bundle_id = api.SHELL_BUNDLE_ID if scenario == "S00" else api.RUST_BUNDLE_ID
    app = api.RUST_SHELL_APP if scenario == "S00" else api.RUST_BENCH_APP
    summary = api.load_rust_build_info()
    return api._run_device(
        engine="rust",
        baseline_id=summary["baseline_id"],
        engine_version=api.rust_engine_version(summary),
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
        build_info=api.rust_build_info(summary, app),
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
    api = facade()
    is_shell = scenario == "S00"
    variant = renderer_variant or api.unity_variants.required_variant(scenario, density)
    app_path = api.discover_unity_app(shell=is_shell, variant=None if is_shell else variant)
    if app_path is None and not is_shell and variant != api.unity_variants.FORWARD:
        raise RuntimeError(
            f"{scenario} {density} runs on the Unity {variant} app, which is not built: "
            f"`benchmark build unity-ios --renderer-variant {variant}`"
        )
    proc_name = api._bundle_process_name(app_path, "WGPU3D")
    unity = api.unity_build_info(shell=is_shell, variant=None if is_shell else variant)
    if not is_shell:
        mismatch = api.bundle_id_mismatch(app_path, str(unity["build"]["bundle_id"]))
        if mismatch:
            raise RuntimeError(mismatch)
    return api._run_device(
        engine="unity",
        baseline_id="U0",
        engine_version=unity["engine_version"],
        build_configuration=unity["build_configuration"],
        build_info=unity["build"],
        bundle_id=api.UNITY_SHELL_BUNDLE_ID if is_shell else str(unity["build"]["bundle_id"]),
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
