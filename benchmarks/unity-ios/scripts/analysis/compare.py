"""Schema validation, legacy-record migration and paired Rust vs Unity comparison logic."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from image_compare import gate_binding_problems  # noqa: E402
from stats import paired_bootstrap_ci, relative_improvement, summarize_samples  # noqa: E402

VALID_STATUSES = {"PASS", "FAIL", "SKIPPED", "BLOCKED", "INVALID", "PROVISIONAL", "NOT_MEASURED"}
VALID_BASELINES = {"B0", "B1", "U0", "SYNTHETIC"}
# 1.0.0: the first records. 1.1.0 adds `build`, `trial`, `render_features` and the memory metrics
# `phys_footprint_peak_mb` / `peak_rss_mb` (see `migrate_legacy_record`).
VALID_SCHEMA_VERSIONS = {"1.0.0", "1.1.0"}
SCHEMA_VERSION = "1.1.0"

# The memory metric compared across engines: task_vm_info.phys_footprint in MiB (2^20 bytes), the
# maximum of the samples taken in the mode's window (see METHODOLOGY.md section 4).
MEMORY_METRIC = "phys_footprint_peak_mb"

# (metric, higher is better). `cpu_process_time_per_frame_ms` comes from Time Profiler runs only.
METRIC_SPECS: list[tuple[str, bool]] = [
    ("frame_interval_p50_ms", False),
    ("frame_interval_p95_ms", False),
    ("frame_interval_p99_ms", False),
    ("gpu_busy_per_frame_ms", False),
    ("cpu_process_time_per_frame_ms", False),
    ("delivered_fps", True),
    ("missed_deadline_rate", False),
    (MEMORY_METRIC, False),
]


def validate_run_result(record: dict[str, Any]) -> list[str]:
    required = [
        "schema_version",
        "run_id",
        "baseline_id",
        "engine",
        "engine_version",
        "build_configuration",
        "suite_version",
        "scenario",
        "scene_density",
        "scene_manifest_hash",
        "asset_hashes",
        "device",
        "os_version",
        "render_settings",
        "workload_duration_s",
        "measurement_method",
        "thermal_state",
        "status",
        "affected_findings",
        "metrics",
        "errors",
        "evidence_paths",
    ]
    errors: list[str] = []
    for k in required:
        if k not in record:
            errors.append(f"Missing required field '{k}'")
    if errors:
        return errors
    if record["schema_version"] not in VALID_SCHEMA_VERSIONS:
        errors.append(f"Invalid schema_version: {record['schema_version']}")
    if record["baseline_id"] not in VALID_BASELINES:
        errors.append(f"Invalid baseline_id: {record['baseline_id']}")
    if record["engine"] not in {"rust", "unity"}:
        errors.append(f"Invalid engine: {record['engine']}")
    if record["status"] not in VALID_STATUSES:
        errors.append(f"Invalid status: {record['status']}")
    return errors


def migrate_legacy_record(record: dict[str, Any]) -> dict[str, Any]:
    """Rename the 1.0.0 memory metric so that the two engines' numbers are never mixed.

    1.0.0 records stored one field, `peak_resident_mb`, measured differently per engine: Unity
    sampled task_vm_info.phys_footprint (the compared metric), the Rust apps getrusage().ru_maxrss
    (peak resident set size, not comparable). Unity's value becomes `phys_footprint_peak_mb`, the
    Rust value `peak_rss_mb` (secondary, never compared).
    """
    metrics = record.get("metrics")
    if not isinstance(metrics, dict) or "peak_resident_mb" not in metrics:
        return record
    legacy = metrics.pop("peak_resident_mb")
    if record.get("engine") == "unity":
        metrics.setdefault(MEMORY_METRIC, legacy)
    else:
        metrics.setdefault("peak_rss_mb", legacy)
    record.setdefault("migrations", []).append("peak_resident_mb")
    return record


def _device_key(run: dict[str, Any]) -> tuple[str, str]:
    dev = run.get("device") or {}
    return (str(dev.get("product_type") or "unknown"), str(run.get("os_version") or "unknown"))


def _trial(run: dict[str, Any]) -> dict[str, Any] | None:
    trial = run.get("trial")
    if isinstance(trial, dict) and trial.get("pair_id"):
        return trial
    return None


def pair_runs(
    rust_runs: list[dict[str, Any]], unity_runs: list[dict[str, Any]]
) -> tuple[list[tuple[dict[str, Any], dict[str, Any]]], list[str]]:
    """Pair Rust and Unity trials by their recorded `trial.pair_id`, never by list position.

    Returns the pairs, ordered by pair id, and problems: runs without a pair id, pair ids with more
    than one run of an engine, and pair ids with only one engine.
    """
    problems: list[str] = []
    by_pair: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for engine, runs in (("rust", rust_runs), ("unity", unity_runs)):
        for run in runs:
            trial = _trial(run)
            if trial is None:
                problems.append(f"run {run['run_id']} has no trial.pair_id")
                continue
            by_pair.setdefault(str(trial["pair_id"]), {"rust": [], "unity": []})[engine].append(run)
    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for pair_id in sorted(by_pair):
        slot = by_pair[pair_id]
        if len(slot["rust"]) != 1 or len(slot["unity"]) != 1:
            problems.append(f"pair {pair_id} has {len(slot['rust'])} Rust and {len(slot['unity'])} Unity runs (needs 1 and 1)")
            continue
        pairs.append((slot["rust"][0], slot["unity"][0]))
    return pairs, problems


def _distinct(runs: list[dict[str, Any]], getter: Any) -> list[Any]:
    return [json.loads(v) for v in sorted({json.dumps(getter(r), sort_keys=True) for r in runs})]


def _preconditions(
    rust_runs: list[dict[str, Any]],
    unity_runs: list[dict[str, Any]],
    visual_gate: dict[str, Any] | None,
) -> tuple[str, str, dict[str, Any]] | None:
    """(status, reason, extra) if these runs cannot be compared at all, else None. Shared by the
    paired rendering comparison and the startup comparison: runs present, a PASS or NOT_DEFINED
    gate bound to the runs, one device and OS, one scene manifest, one build per engine, and only
    PASS/PROVISIONAL runs."""
    if not rust_runs:
        return "NOT_MEASURED", "No Rust runs available.", {}
    if not unity_runs:
        return "BLOCKED", "No Unity reference runs available.", {"rust_run_ids": [r["run_id"] for r in rust_runs]}

    gate_status = (visual_gate or {}).get("status")
    if visual_gate is None or gate_status not in {"PASS", "NOT_DEFINED"}:
        why = (visual_gate or {}).get("reason") or "no visual-equivalence result"
        return "INVALID", f"Visual-equivalence gate {gate_status or 'MISSING'}: {why}", {}
    binding_problems = gate_binding_problems(visual_gate, rust_runs, unity_runs)
    if binding_problems:
        return "INVALID", "Visual-equivalence gate is not bound to these runs: " + "; ".join(binding_problems), {}

    all_runs = rust_runs + unity_runs
    # Every run, not the first of each engine: the same device model and OS, the same scene bytes.
    devices = _distinct(all_runs, _device_key)
    if len(devices) != 1:
        return "INVALID", f"Device or OS mismatch across runs: {devices}", {}
    if devices[0][0] == "unknown":
        return "INVALID", "Device product type unknown; runs cannot be matched to a device.", {}
    hashes = _distinct(all_runs, lambda r: r.get("scene_manifest_hash"))
    if len(hashes) != 1 or hashes[0] in (None, "", "unknown"):
        return "INVALID", f"Scene manifest hash mismatch or unknown across runs: {hashes}", {}
    for engine, runs in (("Rust", rust_runs), ("Unity", unity_runs)):
        builds = _distinct(runs, lambda r: [r.get("engine_version"), r.get("build_configuration")])
        if len(builds) != 1:
            return "INVALID", f"{engine} runs mix builds: {builds}", {}

    for run in all_runs:
        if run["status"] not in {"PASS", "PROVISIONAL"}:
            return "INVALID", f"Run {run['run_id']} has non-comparable status {run['status']}.", {}
    return None


def _provisional_reasons(rust_runs: list[dict[str, Any]], unity_runs: list[dict[str, Any]], visual_gate: dict[str, Any]) -> list[str]:
    reasons: list[str] = []
    if visual_gate.get("status") == "NOT_DEFINED":
        reasons.append(f"no image evidence: {visual_gate.get('reason')}")
    if any(r["status"] == "PROVISIONAL" for r in rust_runs + unity_runs):
        reasons.append("a run is PROVISIONAL")
    if any((r.get("build") or {}).get("git_dirty") for r in rust_runs):
        reasons.append("a Rust build was made from a modified engine tree")
    provisional_builds = sorted(
        {why for r in rust_runs if (r.get("build") or {}).get("provisional") for why in (r["build"].get("provisional_reasons") or ["provisional build"])}
    )
    if provisional_builds:
        reasons.append("Rust build provenance incomplete: " + "; ".join(provisional_builds))
    return reasons


def compare_paired_runs(
    rust_runs: list[dict[str, Any]],
    unity_runs: list[dict[str, Any]],
    visual_gate: dict[str, Any] | None,
) -> dict[str, Any]:
    """Produce a paired comparison record between Rust and Unity runs, failing closed.

    `visual_gate` is `image_compare.load_visual_gate(...)` for the scenario. `None`, or any status
    but PASS and NOT_DEFINED, makes the comparison INVALID; NOT_DEFINED (no gate for this scenario
    or density) caps it at PROVISIONAL. A gate that is not bound to these runs' Rust build, Unity
    build and scene bytes (`image_compare.gate_binding_problems`) makes it INVALID too.
    `headline_valid` is true only for status PASS.
    """

    def result(status: str, reason: str, **extra: Any) -> dict[str, Any]:
        return {
            "status": status,
            "headline_valid": False,
            "reason": reason,
            "visual_gate": visual_gate,
            "metrics": {},
            **extra,
        }

    blocked = _preconditions(rust_runs, unity_runs, visual_gate)
    if blocked is not None:
        status, reason, extra = blocked
        return result(status, reason, **extra)
    all_runs = rust_runs + unity_runs
    devices = _distinct(all_runs, _device_key)

    pairs, pairing_problems = pair_runs(rust_runs, unity_runs)
    if not pairs:
        return result(
            "INVALID",
            "No explicitly paired trials (trial.pair_id); run trials with `benchmark run-pairs`.",
            pairing_problems=pairing_problems,
        )

    compared: dict[str, Any] = {}
    for key, higher_better in METRIC_SPECS:
        r_vals = [r["metrics"].get(key) for r, _ in pairs]
        u_vals = [u["metrics"].get(key) for _, u in pairs]
        if any(v is None for v in r_vals) or any(v is None for v in u_vals):
            compared[key] = {"status": "NOT_MEASURED", "rust_values": r_vals, "unity_values": u_vals, "improvement": None}
            continue
        ci = paired_bootstrap_ci(r_vals, u_vals, higher_is_better=higher_better)  # type: ignore[arg-type]
        compared[key] = {
            "status": "PASS" if ci["improvement_defined"] else "UNDEFINED",
            "n_pairs": len(pairs),
            "rust_values": r_vals,
            "unity_values": u_vals,
            "rust_median": ci["rust_median"],
            "unity_median": ci["unity_median"],
            "median_difference": ci["median_difference"],
            "improvement": ci["improvement_median_ratio"],
            "improvement_note": ci["note"],
            "ci95_low": ci["ci95_low"],
            "ci95_high": ci["ci95_high"],
            "reliable_ci": ci["reliable_ci"],
        }

    reasons = _provisional_reasons(rust_runs, unity_runs, visual_gate)  # type: ignore[arg-type]
    if pairing_problems:
        reasons.append(f"{len(pairing_problems)} pairing problem(s)")
    overall_status = "PROVISIONAL" if reasons else "PASS"
    r0 = rust_runs[0]
    orders = [str((_trial(r) or {}).get("order", "unknown")) for r, _ in pairs]
    return {
        "status": overall_status,
        "headline_valid": overall_status == "PASS",
        "reason": "; ".join(reasons) if reasons else "comparable",
        "visual_gate": visual_gate,
        "scenario": r0["scenario"],
        "scene_density": r0["scene_density"],
        "device": {"product_type": devices[0][0], "os_version": devices[0][1]},
        "n_pairs": len(pairs),
        "pair_ids": [str((_trial(r) or {}).get("pair_id")) for r, _ in pairs],
        "pair_orders": {o: orders.count(o) for o in sorted(set(orders))},
        "pairing_problems": pairing_problems,
        "rust_run_ids": [r["run_id"] for r, _ in pairs],
        "unity_run_ids": [u["run_id"] for _, u in pairs],
        "metrics": compared,
    }



# ---------------------------------------------------------------------------------------------
# Startup. Single-launch trials of each engine (`benchmark startup`), compared by their medians.
# Both apps must have measured with the same clock (`startup_clock.source`): process start
# (sysctl KERN_PROC_PID p_starttime) to the submission of the first presented frame of the loaded
# scene. Records of the earlier clocks (Rust: Swift static init; Unity: Time.realtimeSinceStartup)
# have no source and are refused.

UNKNOWN_CLOCK = "unknown"
# (metric, higher is better). The interactive nudge is not compared: the Rust value includes the
# frame-coalescing wait (B5) and is polled, Unity's is one end-of-frame.
STARTUP_METRIC_SPECS: list[tuple[str, bool]] = [
    ("startup_first_presented_ms", False),
    (MEMORY_METRIC, False),
]


def startup_clock_source(run: dict[str, Any]) -> str:
    clock = run.get("startup_clock")
    if isinstance(clock, dict) and clock.get("source"):
        return str(clock["source"])
    return UNKNOWN_CLOCK


def startup_clock_problems(rust_runs: list[dict[str, Any]], unity_runs: list[dict[str, Any]]) -> list[str]:
    """Why these startup records were not measured with one clock; empty if they were."""
    problems: list[str] = []
    sources: dict[str, list[str]] = {}
    for label, runs in (("Rust", rust_runs), ("Unity", unity_runs)):
        found = sorted({startup_clock_source(r) for r in runs})
        sources[label] = found
        if UNKNOWN_CLOCK in found:
            ids = [r["run_id"] for r in runs if startup_clock_source(r) == UNKNOWN_CLOCK]
            problems.append(f"{label} startup records without a clock source (they predate the common process-start clock): {', '.join(ids[:5])}")
        if len(found) > 1:
            problems.append(f"{label} startup records mix clock sources: {found}")
    if not problems and sources["Rust"] != sources["Unity"]:
        problems.append(f"startup clock sources differ: Rust {sources['Rust'][0]}, Unity {sources['Unity'][0]}")
    return problems


def compare_startup_runs(
    rust_runs: list[dict[str, Any]],
    unity_runs: list[dict[str, Any]],
    visual_gate: dict[str, Any] | None,
) -> dict[str, Any]:
    """Startup comparison of one scene, failing closed like `compare_paired_runs`, and refusing
    (INVALID) records whose clock sources differ or are unknown. Trials are single launches, not
    pairs: the metrics are the medians of each engine's trials (no CI)."""

    def result(status: str, reason: str, **extra: Any) -> dict[str, Any]:
        return {"kind": "startup", "status": status, "headline_valid": False, "reason": reason, "visual_gate": visual_gate, "metrics": {}, **extra}

    clock_problems = startup_clock_problems(rust_runs, unity_runs) if rust_runs and unity_runs else []
    if clock_problems:
        return result("INVALID", "Startup clocks not comparable: " + "; ".join(clock_problems))
    blocked = _preconditions(rust_runs, unity_runs, visual_gate)
    if blocked is not None:
        status, reason, extra = blocked
        return result(status, reason, **extra)

    compared: dict[str, Any] = {}
    for key, higher_better in STARTUP_METRIC_SPECS:
        r_vals = [r["metrics"].get(key) for r in rust_runs]
        u_vals = [u["metrics"].get(key) for u in unity_runs]
        if any(v is None for v in r_vals) or any(v is None for v in u_vals):
            compared[key] = {"status": "NOT_MEASURED", "rust_values": r_vals, "unity_values": u_vals, "improvement": None}
            continue
        r_med = summarize_samples(r_vals)["median"]  # type: ignore[arg-type]
        u_med = summarize_samples(u_vals)["median"]  # type: ignore[arg-type]
        improvement = relative_improvement(r_med, u_med, higher_is_better=higher_better)  # type: ignore[arg-type]
        compared[key] = {
            "status": "PASS" if improvement is not None else "UNDEFINED",
            "n_rust": len(r_vals),
            "n_unity": len(u_vals),
            "rust_values": r_vals,
            "unity_values": u_vals,
            "rust_median": r_med,
            "unity_median": u_med,
            "median_difference": (r_med - u_med) if r_med is not None and u_med is not None else None,  # type: ignore[operator]
            "improvement": improvement,
        }
    reasons = _provisional_reasons(rust_runs, unity_runs, visual_gate)  # type: ignore[arg-type]
    status = "PROVISIONAL" if reasons else "PASS"
    return {
        "kind": "startup",
        "status": status,
        "headline_valid": status == "PASS",
        "reason": "; ".join(reasons) if reasons else "comparable",
        "visual_gate": visual_gate,
        "startup_clock": startup_clock_source(rust_runs[0]),
        "scenario": rust_runs[0]["scenario"],
        "scene_density": rust_runs[0]["scene_density"],
        "rust_run_ids": [r["run_id"] for r in rust_runs],
        "unity_run_ids": [u["run_id"] for u in unity_runs],
        "metrics": compared,
    }


# ---------------------------------------------------------------------------------------------
# Which records a comparison takes. runs/ keeps every record ever made; a comparison is of the
# current builds only (the apps the build summaries record), and for startup of records that have a
# clock source. Excluded records are counted with the reason; `compare --include-all-records` turns
# the filter off (the comparison then refuses mixed builds or clocks, as before).

def _run_app(run: dict[str, Any]) -> str:
    app = (run.get("build") or {}).get("app")
    if app:
        return str(app)
    shell = run.get("scenario") == "S00"
    if run.get("engine") == "unity":
        return "UnityBenchShell" if shell else "UnityBench"
    return "WGPU3DBenchShell" if shell else "WGPU3DBench"


def run_build_fingerprint(run: dict[str, Any]) -> str | None:
    """The app fingerprint a run record names: `build.app_fingerprint` (Rust), `build.build_id`
    (Unity); None if it names none."""
    build = run.get("build") or {}
    fp = build.get("app_fingerprint") if run.get("engine") == "rust" else build.get("build_id")
    return str(fp) if fp and fp != "unknown" else None


def filter_current_records(
    runs: list[dict[str, Any]],
    current_builds: dict[str, dict[str, str] | None],
    startup: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Keep the records of the current builds: `current_builds` is `{"rust": {app: fingerprint},
    "unity": {app: fingerprint}}` from the build summaries (None for an engine without one: its
    records are not filtered by build, and the report says so). With `startup`, records without a
    startup clock source (they predate the common clock) are excluded too. Returns the kept records
    and a report: how many were excluded, per reason, and which."""
    kept: list[dict[str, Any]] = []
    excluded: list[dict[str, str]] = []
    for run in runs:
        engine = str(run.get("engine"))
        builds = current_builds.get(engine)
        reason = None
        if builds is not None:
            want = builds.get(_run_app(run))
            have = run_build_fingerprint(run)
            if not want:
                reason = f"{engine}: no current build of {_run_app(run)}"
            elif not have:
                reason = f"{engine}: record names no app fingerprint (predates build binding)"
            elif have != want:
                reason = f"{engine}: record of another build than the current {_run_app(run)}"
        if reason is None and startup and startup_clock_source(run) == UNKNOWN_CLOCK:
            reason = f"{engine}: no startup clock source (predates the common process-start clock)"
        if reason is None:
            kept.append(run)
        else:
            excluded.append({"run_id": str(run.get("run_id")), "reason": reason})
    by_reason: dict[str, int] = {}
    for e in excluded:
        by_reason[e["reason"]] = by_reason.get(e["reason"], 0) + 1
    report = {
        "applied": True,
        "current_builds": {k: (dict(v) if v is not None else None) for k, v in current_builds.items()},
        "unfiltered_engines": sorted(k for k, v in current_builds.items() if v is None),
        "startup_clock_required": startup,
        "considered": len(runs),
        "kept": len(kept),
        "excluded": len(excluded),
        "excluded_by_reason": dict(sorted(by_reason.items())),
        "excluded_runs": excluded,
    }
    return kept, report


def load_runs(runs_root: Path, include_synthetic: bool = False) -> list[dict[str, Any]]:
    loaded: list[dict[str, Any]] = []
    if not runs_root.is_dir():
        return loaded
    for child in sorted(runs_root.iterdir()):
        meta_path = child / "measurements.json"
        if not meta_path.is_file():
            continue
        rec = json.loads(meta_path.read_text(encoding="utf-8"))
        if not include_synthetic and rec.get("baseline_id") == "SYNTHETIC":
            continue
        if not validate_run_result(rec):
            loaded.append(migrate_legacy_record(rec))
    return loaded
