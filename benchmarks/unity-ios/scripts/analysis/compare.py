"""Schema validation, legacy-record migration and paired Rust vs Unity comparison logic."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from baselines import is_candidate, is_valid_record_baseline  # noqa: E402
from unity_variants import FORWARD, required_variant, run_variant, variant_problems  # noqa: E402
from image_compare import gate_binding_problems  # noqa: E402
from stats import paired_bootstrap_ci, relative_improvement, summarize_samples  # noqa: E402

VALID_STATUSES = {"PASS", "FAIL", "SKIPPED", "BLOCKED", "INVALID", "PROVISIONAL", "NOT_MEASURED"}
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
    # Any registered-style id or candidate (baselines.RECORD_BASELINE_PATTERN): which ids are
    # registered is the registry's business, not the record's.
    if not is_valid_record_baseline(record["baseline_id"]):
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


# Pair kinds. `run-pairs` pairs a Rust and a Unity trial (cross_engine); `run --pair-kind
# same-engine` pairs two builds of one engine, e.g. Rust B1 and B2 (same_engine). Each kind has
# its own comparison: the default Rust-vs-Unity `compare` and `compare --a ENGINE:ID --b ...`.
CROSS_ENGINE = "cross_engine"
SAME_ENGINE = "same_engine"
UNKNOWN_KIND = "unknown"


def pair_kinds(runs: list[dict[str, Any]]) -> dict[str, str]:
    """The kind of every pair id among `runs` (all records, before any selection): the kind a
    record states (`trial.kind`), else inferred from the engines of the pair's records: both
    engines is cross_engine, two or more records of one engine is same_engine, a single record
    is unknown (a pair whose other half failed or is elsewhere)."""
    stated: dict[str, set[str]] = {}
    engines: dict[str, list[str]] = {}
    for run in runs:
        trial = _trial(run)
        if trial is None:
            continue
        pid = str(trial["pair_id"])
        engines.setdefault(pid, []).append(str(run.get("engine")))
        if trial.get("kind") in (CROSS_ENGINE, SAME_ENGINE):
            stated.setdefault(pid, set()).add(str(trial["kind"]))
    kinds: dict[str, str] = {}
    for pid, engs in engines.items():
        if len(stated.get(pid, ())) == 1:
            kinds[pid] = next(iter(stated[pid]))
        elif len(set(engs)) > 1:
            kinds[pid] = CROSS_ENGINE
        elif len(engs) > 1:
            kinds[pid] = SAME_ENGINE
        else:
            kinds[pid] = UNKNOWN_KIND
    return kinds


def run_pair_kind(run: dict[str, Any], kinds: dict[str, str]) -> str | None:
    """The kind of a record's pair (`pair_kinds`), None for a record without a pair id."""
    trial = _trial(run)
    return kinds.get(str(trial["pair_id"]), UNKNOWN_KIND) if trial else None


def exclude_pair_kind(
    runs: list[dict[str, Any]], kinds: dict[str, str], exclude: str, reason: str, report: dict[str, Any] | None = None
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Drop the records whose pair is of kind `exclude`, counting them in `report` (a
    `record_filter`, created if None) under `reason`. Such records belong to the other kind of
    comparison, so they are not pairing problems of this one."""
    report = report if report is not None else {"applied": False, "considered": len(runs), "kept": len(runs), "excluded": 0}
    kept: list[dict[str, Any]] = []
    dropped: list[dict[str, str]] = []
    for run in runs:
        if run_pair_kind(run, kinds) == exclude:
            dropped.append({"run_id": str(run.get("run_id")), "reason": reason})
        else:
            kept.append(run)
    if dropped:
        report["excluded"] = int(report.get("excluded", 0)) + len(dropped)
        report["kept"] = int(report.get("kept", len(runs))) - len(dropped)
        by_reason = dict(report.get("excluded_by_reason") or {})
        by_reason[reason] = by_reason.get(reason, 0) + len(dropped)
        report["excluded_by_reason"] = dict(sorted(by_reason.items()))
        report["excluded_runs"] = list(report.get("excluded_runs") or []) + dropped
    return kept, report


def pair_runs_by_side(
    sides: dict[str, list[dict[str, Any]]]
) -> tuple[list[tuple[dict[str, Any], ...]], list[str]]:
    """Pair the records of two sides (`{"A": runs, "B": runs}`, in that order) by their
    `trial.pair_id`, never by list position. Returns the pairs ordered by pair id, and problems:
    runs without a pair id, and pair ids without exactly one record of each side."""
    labels = list(sides)
    problems: list[str] = []
    by_pair: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for label, runs in sides.items():
        for run in runs:
            trial = _trial(run)
            if trial is None:
                problems.append(f"run {run['run_id']} has no trial.pair_id")
                continue
            by_pair.setdefault(str(trial["pair_id"]), {lab: [] for lab in labels})[label].append(run)
    pairs: list[tuple[dict[str, Any], ...]] = []
    for pair_id in sorted(by_pair):
        slot = by_pair[pair_id]
        if any(len(slot[lab]) != 1 for lab in labels):
            counts = " and ".join(f"{len(slot[lab])} {lab}" for lab in labels)
            problems.append(f"pair {pair_id} has {counts} runs (needs 1 and 1)")
            continue
        pairs.append(tuple(slot[lab][0] for lab in labels))
    return pairs, problems


def pair_runs(
    rust_runs: list[dict[str, Any]], unity_runs: list[dict[str, Any]]
) -> tuple[list[tuple[dict[str, Any], dict[str, Any]]], list[str]]:
    """Pair Rust and Unity trials by their recorded `trial.pair_id`, never by list position.

    Returns the pairs, ordered by pair id, and problems: runs without a pair id, pair ids with more
    than one run of an engine, and pair ids with only one engine.
    """
    pairs, problems = pair_runs_by_side({"Rust": rust_runs, "Unity": unity_runs})
    return [(r, u) for r, u in pairs], problems  # type: ignore[misc]


def _distinct(runs: list[dict[str, Any]], getter: Any) -> list[Any]:
    return [json.loads(v) for v in sorted({json.dumps(getter(r), sort_keys=True) for r in runs})]


def _invalid_reasons(
    rust_runs: list[dict[str, Any]],
    unity_runs: list[dict[str, Any]],
    visual_gate: dict[str, Any] | None,
) -> list[str]:
    """Why these runs' comparison is INVALID; empty if it is not. Shared by the paired rendering
    comparison and the startup comparison: a PASS or NOT_DEFINED gate bound to the runs, one
    device and OS, one scene manifest, one build per engine, only PASS/PROVISIONAL runs, and Unity
    runs of the renderer variant their scene requires.
    Every reason is listed (not only the first): the numbers are still computed and shown, and
    the reasons say why they are not a result."""
    reasons: list[str] = []
    gate_status = (visual_gate or {}).get("status")
    if visual_gate is None or gate_status not in {"PASS", "NOT_DEFINED"}:
        why = (visual_gate or {}).get("reason") or "no visual-equivalence result"
        reasons.append(f"Visual-equivalence gate {gate_status or 'MISSING'}: {why}")
    else:
        binding_problems = gate_binding_problems(visual_gate, rust_runs, unity_runs)
        if binding_problems:
            reasons.append("Visual-equivalence gate is not bound to these runs: " + "; ".join(binding_problems))
    reasons.extend(_comparability_problems({"Rust": rust_runs, "Unity": unity_runs}))
    # Unity must have shaded what the engine shaded: the scene's renderer variant (Forward drops
    # local lights beyond 8 per object; suite spec unity_renderer).
    reasons.extend(variant_problems(unity_runs))
    return reasons


def _comparability_problems(sides: dict[str, list[dict[str, Any]]]) -> list[str]:
    """Device/OS, scene bytes, one build per side, and run statuses PASS/PROVISIONAL."""
    problems: list[str] = []
    all_runs = [r for runs in sides.values() for r in runs]
    # Every run, not the first of each engine: the same device model and OS, the same scene bytes.
    devices = _distinct(all_runs, _device_key)
    if len(devices) != 1:
        problems.append(f"Device or OS mismatch across runs: {devices}")
    elif devices[0][0] == "unknown":
        problems.append("Device product type unknown; runs cannot be matched to a device.")
    hashes = _distinct(all_runs, lambda r: r.get("scene_manifest_hash"))
    if len(hashes) != 1 or hashes[0] in (None, "", "unknown"):
        problems.append(f"Scene manifest hash mismatch or unknown across runs: {hashes}")
    for label, runs in sides.items():
        builds = _distinct(runs, lambda r: [r.get("engine_version"), r.get("build_configuration")])
        if len(builds) != 1:
            problems.append(f"{label} runs mix builds: {builds}")
    bad = [r for r in all_runs if r["status"] not in {"PASS", "PROVISIONAL"}]
    if bad:
        problems.append(f"Run {bad[0]['run_id']} has non-comparable status {bad[0]['status']}" + (f" (and {len(bad) - 1} more)" if len(bad) > 1 else "") + ".")
    return problems


def _rust_build_reasons(label: str, runs: list[dict[str, Any]]) -> list[str]:
    reasons: list[str] = []
    candidates = sorted({str(r.get("baseline_id")) for r in runs if is_candidate(r.get("baseline_id"))})
    if candidates:
        reasons.append(f"{label} is a candidate build ({', '.join(candidates)}): not a registered baseline")
    if any((r.get("build") or {}).get("git_dirty") for r in runs):
        reasons.append(f"a {label} build was made from a modified engine tree")
    provisional_builds = sorted(
        {why for r in runs if (r.get("build") or {}).get("provisional") for why in (r["build"].get("provisional_reasons") or ["provisional build"])}
    )
    if provisional_builds:
        reasons.append(f"{label} build provenance incomplete: " + "; ".join(provisional_builds))
    return reasons


def _provisional_reasons(rust_runs: list[dict[str, Any]], unity_runs: list[dict[str, Any]], visual_gate: dict[str, Any] | None) -> list[str]:
    reasons: list[str] = []
    if (visual_gate or {}).get("status") == "NOT_DEFINED":
        reasons.append(f"no image evidence: {(visual_gate or {}).get('reason')}")
    if any(r["status"] == "PROVISIONAL" for r in rust_runs + unity_runs):
        reasons.append("a run is PROVISIONAL")
    reasons.extend(_rust_build_reasons("Rust", rust_runs))
    return reasons


# What a comparison that is not PASS says about its numbers (also in the CLI's summary).
NOT_HEADLINE = "NOT A HEADLINE RESULT"


def _status_of(invalid: list[str], provisional: list[str]) -> str:
    return "INVALID" if invalid else ("PROVISIONAL" if provisional else "PASS")


def _validity_fields(status: str, invalid: list[str], provisional: list[str]) -> dict[str, Any]:
    """`status`, `headline_valid`, `reason` and what the numbers may be used for: only a PASS is
    a headline result; the numbers of an INVALID or PROVISIONAL comparison are shown so that the
    problem can be understood, never cited."""
    reasons = invalid + provisional
    return {
        "status": status,
        "headline_valid": status == "PASS",
        "reason": "; ".join(reasons) if reasons else "comparable",
        "invalid_reasons": invalid,
        "provisional_reasons": provisional,
        "numbers": "headline" if status == "PASS" else f"{NOT_HEADLINE} ({status}): for diagnosis only, do not cite",
    }


def _paired_metrics(pairs: list[tuple[dict[str, Any], ...]], names: tuple[str, str] = ("rust", "unity")) -> dict[str, Any]:
    """Per metric, the paired bootstrap of side 0 against side 1 (improvement of side 0), over the
    pairs that have the metric on both sides. A metric missing from some pairs is PARTIAL (its
    numbers are over the others), from all NOT_MEASURED."""
    a_name, b_name = names
    compared: dict[str, Any] = {}
    for key, higher_better in METRIC_SPECS:
        a_all = [p[0]["metrics"].get(key) for p in pairs]
        b_all = [p[1]["metrics"].get(key) for p in pairs]
        both = [(a, b) for a, b in zip(a_all, b_all) if a is not None and b is not None]
        if not both:
            compared[key] = {"status": "NOT_MEASURED", f"{a_name}_values": a_all, f"{b_name}_values": b_all, "improvement": None}
            continue
        a_vals = [a for a, _ in both]
        b_vals = [b for _, b in both]
        ci = paired_bootstrap_ci(a_vals, b_vals, higher_is_better=higher_better)  # type: ignore[arg-type]
        missing = len(pairs) - len(both)
        compared[key] = {
            "status": ("PARTIAL" if missing else "PASS") if ci["improvement_defined"] else "UNDEFINED",
            "n_pairs": len(both),
            "pairs_missing_metric": missing,
            f"{a_name}_values": a_vals,
            f"{b_name}_values": b_vals,
            f"{a_name}_median": ci["rust_median"],
            f"{b_name}_median": ci["unity_median"],
            "median_difference": ci["median_difference"],
            "improvement": ci["improvement_median_ratio"],
            "improvement_note": ci["note"],
            "ci95_low": ci["ci95_low"],
            "ci95_high": ci["ci95_high"],
            "reliable_ci": ci["reliable_ci"],
        }
    return compared


def _device_field(runs: list[dict[str, Any]]) -> dict[str, Any]:
    devices = _distinct(runs, _device_key)
    if len(devices) == 1:
        return {"product_type": devices[0][0], "os_version": devices[0][1]}
    return {"mixed": [{"product_type": d[0], "os_version": d[1]} for d in devices]}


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

    The numbers are computed whenever there are pairs, whatever the status: an INVALID comparison
    (a failed gate, say) still shows them, with `status`, `invalid_reasons` and `numbers` saying
    that they are not a result.
    """

    def result(status: str, reason: str, **extra: Any) -> dict[str, Any]:
        return {
            "status": status,
            "headline_valid": False,
            "reason": reason,
            "numbers": f"{NOT_HEADLINE} ({status}): nothing to compare",
            "visual_gate": visual_gate,
            "metrics": {},
            **extra,
        }

    if not rust_runs:
        return result("NOT_MEASURED", "No Rust runs available.")
    if not unity_runs:
        return result("BLOCKED", "No Unity reference runs available.", rust_run_ids=[r["run_id"] for r in rust_runs])
    invalid = _invalid_reasons(rust_runs, unity_runs, visual_gate)
    pairs, pairing_problems = pair_runs(rust_runs, unity_runs)
    if not pairs:
        return result(
            "INVALID",
            "; ".join(["No explicitly paired trials (trial.pair_id); run trials with `benchmark run-pairs`."] + invalid),
            invalid_reasons=["no paired trials"] + invalid,
            pairing_problems=pairing_problems,
        )

    provisional = _provisional_reasons(rust_runs, unity_runs, visual_gate)
    if pairing_problems:
        provisional.append(f"{len(pairing_problems)} pairing problem(s)")
    status = _status_of(invalid, provisional)
    r0 = rust_runs[0]
    orders = [str((_trial(r) or {}).get("order", "unknown")) for r, _ in pairs]
    return {
        "kind": "rust_vs_unity",
        **_validity_fields(status, invalid, provisional),
        "visual_gate": visual_gate,
        "scenario": r0["scenario"],
        "scene_density": r0["scene_density"],
        "device": _device_field(rust_runs + unity_runs),
        "n_pairs": len(pairs),
        "pair_ids": [str((_trial(r) or {}).get("pair_id")) for r, _ in pairs],
        "pair_orders": {o: orders.count(o) for o in sorted(set(orders))},
        "pairing_problems": pairing_problems,
        "rust_run_ids": [r["run_id"] for r, _ in pairs],
        "unity_run_ids": [u["run_id"] for _, u in pairs],
        "metrics": _paired_metrics(pairs),
    }


# ---------------------------------------------------------------------------------------------
# Engine vs engine. Two builds of the same engine (e.g. Rust B1 and B2, or a baseline and a
# candidate), paired by `trial.pair_id` (`run --pair-kind same-engine --pair-side A|B`). There
# is no image gate between them (the gate is Rust against Unity); the comparison says how B
# differs from A on the same device, scene and method.


def parse_engine_spec(spec: str) -> tuple[str, str]:
    """`rust:B1` -> ("rust", "B1"); ValueError for anything else."""
    engine, sep, baseline = (spec or "").partition(":")
    if not sep or engine not in {"rust", "unity"} or not is_valid_record_baseline(baseline):
        raise ValueError(f"{spec!r} is not ENGINE:BASELINE (for example rust:B1, rust:candidate-fix, unity:U0)")
    return engine, baseline


def compare_engine_runs(
    a_runs: list[dict[str, Any]],
    b_runs: list[dict[str, Any]],
    a_spec: str,
    b_spec: str,
) -> dict[str, Any]:
    """Paired comparison of two builds of one engine. `improvement` is B's against A (positive:
    B better; for lower-is-better metrics 1 - B/A). INVALID for runs that cannot be compared
    (device, scene bytes, a side mixing builds, failed runs, the two specs of different engines);
    PROVISIONAL for a candidate, dirty or otherwise provisional build, PROVISIONAL runs, or pairing
    problems. The numbers are computed whenever there are pairs."""
    a_engine, _ = parse_engine_spec(a_spec)
    b_engine, _ = parse_engine_spec(b_spec)
    gate = {"status": "NOT_APPLICABLE", "reason": "same-engine comparison: the cross-engine image gate does not apply"}
    base: dict[str, Any] = {"kind": "engine_vs_engine", "a": a_spec, "b": b_spec, "visual_gate": gate}

    def result(status: str, reason: str, **extra: Any) -> dict[str, Any]:
        return {**base, "status": status, "headline_valid": False, "reason": reason,
                "numbers": f"{NOT_HEADLINE} ({status}): nothing to compare", "metrics": {}, **extra}

    if a_engine != b_engine:
        return result("INVALID", f"{a_spec} and {b_spec} are different engines: use the default Rust-vs-Unity compare")
    if a_spec == b_spec:
        return result("INVALID", f"--a and --b are both {a_spec}")
    # A run that did not complete leaves its pair out (PROVISIONAL, named), rather than making
    # the whole comparison INVALID: its partner build's trial is still a measurement.
    failed = [r for r in a_runs + b_runs if r["status"] not in {"PASS", "PROVISIONAL"}]
    a_runs = [r for r in a_runs if r not in failed]
    b_runs = [r for r in b_runs if r not in failed]
    if not a_runs or not b_runs:
        missing = a_spec if not a_runs else b_spec
        return result("NOT_MEASURED", f"No completed {missing} runs available.", failed_run_ids=[r["run_id"] for r in failed])
    invalid = _comparability_problems({a_spec: a_runs, b_spec: b_runs})
    methods = sorted({str(r.get("measurement_method")) for r in a_runs + b_runs})
    if len(methods) != 1:
        invalid.append(f"runs mix measurement methods: {methods} (pass --method)")
    pairs, pairing_problems = pair_runs_by_side({"A": a_runs, "B": b_runs})
    if not pairs:
        return result(
            "INVALID",
            "No paired trials of A and B (trial.pair_id); run them with `benchmark run --pair-kind same-engine --pair-side A|B`.",
            invalid_reasons=["no paired trials"] + invalid,
            pairing_problems=pairing_problems,
        )
    provisional: list[str] = []
    if failed:
        provisional.append(
            f"{len(failed)} run(s) did not complete and their pairs are left out: "
            + ", ".join(f"{r['run_id']} ({r['status']})" for r in failed)
        )
    if any(r["status"] == "PROVISIONAL" for r in a_runs + b_runs):
        provisional.append("a run is PROVISIONAL")
    if a_engine == "rust":
        provisional += _rust_build_reasons(f"A ({a_spec})", a_runs) + _rust_build_reasons(f"B ({b_spec})", b_runs)
    if pairing_problems:
        provisional.append(f"{len(pairing_problems)} pairing problem(s)")
    status = _status_of(invalid, provisional)
    # Side 0 of the bootstrap is B: its improvement is B's against A.
    metrics = _paired_metrics([(b, a) for a, b in pairs], names=("b", "a"))
    for m in metrics.values():
        a_med, b_med = m.get("a_median"), m.get("b_median")
        m["b_relative_change"] = (b_med / a_med - 1.0) if isinstance(a_med, (int, float)) and isinstance(b_med, (int, float)) and a_med else None
    orders = [str((_trial(b) or {}).get("order", "unknown")) for _, b in pairs]
    a0 = a_runs[0]
    return {
        **base,
        **_validity_fields(status, invalid, provisional),
        "scenario": a0["scenario"],
        "scene_density": a0["scene_density"],
        "measurement_method": methods[0] if len(methods) == 1 else methods,
        "device": _device_field(a_runs + b_runs),
        "n_pairs": len(pairs),
        "pair_ids": [str((_trial(a) or {}).get("pair_id")) for a, _ in pairs],
        "pair_orders": {o: orders.count(o) for o in sorted(set(orders))},
        "pairing_problems": pairing_problems,
        "a_run_ids": [a["run_id"] for a, _ in pairs],
        "b_run_ids": [b["run_id"] for _, b in pairs],
        "failed_run_ids": [r["run_id"] for r in failed],
        "improvement_of": "B over A (positive: B better)",
        "metrics": metrics,
    }


def newest_build_only(
    runs: list[dict[str, Any]], label: str, report: dict[str, Any]
) -> list[dict[str, Any]]:
    """The records of the newest build among `runs` (by the latest run id, which starts with its
    UTC time); the others are counted in `report` (a record_filter). An engine-vs-engine
    comparison cannot use the current-build filter: one side is usually not the current build."""
    def build_key(r: dict[str, Any]) -> str:
        return run_build_fingerprint(r) or f"{r.get('engine_version')}|{r.get('build_configuration')}"

    latest: dict[str, str] = {}
    for r in runs:
        k = build_key(r)
        latest[k] = max(latest.get(k, ""), str(r.get("run_id")))
    if len(latest) <= 1:
        return runs
    keep = max(latest, key=lambda k: latest[k])
    reason = f"{label}: record of an older build than the newest {label} build"
    kept = [r for r in runs if build_key(r) == keep]
    dropped = [{"run_id": str(r.get("run_id")), "reason": reason} for r in runs if build_key(r) != keep]
    report["excluded"] = int(report.get("excluded", 0)) + len(dropped)
    report["kept"] = int(report.get("kept", 0)) - len(dropped)
    by_reason = dict(report.get("excluded_by_reason") or {})
    by_reason[reason] = by_reason.get(reason, 0) + len(dropped)
    report["excluded_by_reason"] = dict(sorted(by_reason.items()))
    report["excluded_runs"] = list(report.get("excluded_runs") or []) + dropped
    return kept


def summary_lines(comp: dict[str, Any]) -> list[str]:
    """A short human summary of a comparison, its validity first: what the CLI prints after the
    JSON. Numbers of a comparison that is not PASS are labelled as not a result."""
    status = comp.get("status")
    banner = "HEADLINE RESULT" if comp.get("headline_valid") else NOT_HEADLINE
    if comp.get("kind") == "engine_vs_engine":
        title = f"{comp.get('a')} vs {comp.get('b')} (engine vs engine)"
        sides = ("a", "b")
    elif comp.get("kind") == "startup":
        title = "Rust vs Unity startup"
        sides = ("rust", "unity")
    else:
        title = f"Rust {comp.get('rust_baseline', '')} vs Unity U0".replace("  ", " ")
        sides = ("rust", "unity")
    where = " ".join(str(comp.get(k)) for k in ("scenario", "scene_density") if comp.get(k))
    lines = [f"=== {status}: {banner} === {title} {where}".rstrip()]
    for why in comp.get("invalid_reasons") or []:
        lines.append(f"  INVALID because: {why}")
    for why in comp.get("provisional_reasons") or []:
        lines.append(f"  PROVISIONAL because: {why}")
    if not comp.get("invalid_reasons") and not comp.get("provisional_reasons") and comp.get("reason") and status != "PASS":
        lines.append(f"  {comp.get('reason')}")
    metrics = comp.get("metrics") or {}
    if metrics:
        tag = "" if comp.get("headline_valid") else f"   [{status}, not a result]"
        lines.append(f"  {'metric':<32} {sides[0] + ' median':>14} {sides[1] + ' median':>14} {'improvement':>12}  95% CI{tag}")
        for key, m in metrics.items():
            def f(v: Any) -> str:
                return f"{v:.3f}" if isinstance(v, (int, float)) and not isinstance(v, bool) else "-"
            imp = m.get("improvement")
            imp_s = f"{imp * 100:+.1f}%" if isinstance(imp, (int, float)) else str(m.get("status"))
            ci = (
                f"{m['ci95_low'] * 100:+.1f}% .. {m['ci95_high'] * 100:+.1f}%"
                if isinstance(m.get("ci95_low"), (int, float)) and isinstance(m.get("ci95_high"), (int, float))
                else ""
            )
            lines.append(f"  {key:<32} {f(m.get(sides[0] + '_median')):>14} {f(m.get(sides[1] + '_median')):>14} {imp_s:>12}  {ci}")
    rf = comp.get("record_filter") or {}
    if rf.get("excluded"):
        lines.append(f"  records excluded: {rf['excluded']} of {rf.get('considered')} ({'; '.join(f'{n} x {r}' for r, n in (rf.get('excluded_by_reason') or {}).items())})")
    return lines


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
    pairs: the metrics are the medians of each engine's trials (no CI). As there, the numbers are
    computed whenever both engines have records, whatever the status."""

    def result(status: str, reason: str, **extra: Any) -> dict[str, Any]:
        return {"kind": "startup", "status": status, "headline_valid": False, "reason": reason,
                "numbers": f"{NOT_HEADLINE} ({status}): nothing to compare", "visual_gate": visual_gate, "metrics": {}, **extra}

    if not rust_runs:
        return result("NOT_MEASURED", "No Rust runs available.")
    if not unity_runs:
        return result("BLOCKED", "No Unity reference runs available.", rust_run_ids=[r["run_id"] for r in rust_runs])
    invalid: list[str] = []
    clock_problems = startup_clock_problems(rust_runs, unity_runs)
    if clock_problems:
        invalid.append("Startup clocks not comparable: " + "; ".join(clock_problems))
    invalid.extend(_invalid_reasons(rust_runs, unity_runs, visual_gate))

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
    provisional = _provisional_reasons(rust_runs, unity_runs, visual_gate)
    status = _status_of(invalid, provisional)
    return {
        "kind": "startup",
        **_validity_fields(status, invalid, provisional),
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


def unity_build_key(app: str, variant: str | None) -> str:
    """The key of a Unity app in `current_builds`: each renderer variant is its own app (the
    Forward one keeps the bare name, e.g. `UnityBench`; Forward+ is `UnityBench[forward_plus]`)."""
    return app if variant in (None, FORWARD) else f"{app}[{variant}]"


def _current_build_key(run: dict[str, Any]) -> str:
    """Which current build a record is of: for Unity, the app of the scene's renderer variant
    (suite spec unity_renderer), so S07's Forward+ build is not taken as current for S09. A Unity
    record of another variant than its scene's is checked against its own variant's build, so that
    it is kept and refused by compare for the renderer (as with --include-all-records)."""
    app = _run_app(run)
    if run.get("engine") != "unity":
        return app
    variant = run_variant(run) or required_variant(run.get("scenario"), run.get("scene_density"))  # type: ignore[arg-type]
    return unity_build_key(app, variant)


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
    "unity": {unity_build_key(app, variant): fingerprint}}` from the build summaries (None for an engine without one: its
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
            key = _current_build_key(run)
            want = builds.get(key)
            have = run_build_fingerprint(run)
            if not want:
                reason = f"{engine}: no current build of {key}"
            elif not have:
                reason = f"{engine}: record names no app fingerprint (predates build binding)"
            elif have != want:
                reason = f"{engine}: record of another build than the current {key}"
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
