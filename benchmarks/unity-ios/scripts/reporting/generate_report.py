"""Automated Phase 0 report generator from recorded raw measurements."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPTS_DIR / "analysis") not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR / "analysis"))

from compare import SAME_ENGINE, MEMORY_METRIC, load_runs, pair_kinds, run_pair_kind, startup_clock_source  # noqa: E402
from image_compare import capture_method_kind, equivalence_file_name, gate_binding_problems, load_visual_gate  # noqa: E402
from stats import relative_improvement, summarize_samples  # noqa: E402

BENCH_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = BENCH_ROOT.parents[1]
OUT_ROOT = REPO_ROOT / "out" / "unity-ios-phase0"
SUITE_SPEC = BENCH_ROOT / "shared" / "manifests" / "suite-spec.json"


def _improvement_str(imp: float | None, rust: Any, unity: Any) -> str:
    """A relative improvement, or why there is none: a zero Unity value makes it undefined."""
    if imp is not None:
        return f"{imp * 100:+.1f}%"
    if rust is not None and unity is not None:
        return "undefined (Unity value 0)"
    return "NOT_MEASURED"


def _fmt(val: Any, unit: str = "", digits: int = 3) -> str:
    if val is None:
        return "NOT_MEASURED"
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, int):
        return f"{val}{unit}"
    if isinstance(val, float):
        return f"{val:.{digits}f}{unit}"
    return str(val)


def _summarize_metric(items: list[dict[str, Any]], key: str) -> dict[str, Any]:
    vals = [x["metrics"].get(key) for x in items if x["metrics"].get(key) is not None]
    if not vals:
        return {"count": 0, "median": None, "p95": None}
    return summarize_samples(vals)


def _group_engine_runs(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    non_render_methods = {"app_startup", "app_idle", "app_checkpoints"}
    grouped: dict[tuple[str, str, int, str], list[dict[str, Any]]] = {}
    for r in runs:
        rs = r.get("render_settings", {})
        if rs.get("render_mode", "continuous") != "continuous":
            continue
        if r.get("measurement_method") in non_render_methods:
            continue
        key = (
            r["scenario"],
            r["scene_density"],
            int(rs.get("target_fps", 60)),
            r["measurement_method"],
        )
        grouped.setdefault(key, []).append(r)

    rows: list[dict[str, Any]] = []
    for (scenario, density, fps, method), items in sorted(grouped.items()):
        uploads = [x["metrics"].get("upload_bytes_total") for x in items if x["metrics"].get("upload_bytes_total") is not None]
        cbs = [x["metrics"].get("command_buffers_per_frame") for x in items if x["metrics"].get("command_buffers_per_frame") is not None]
        rows.append(
            {
                "scenario": scenario,
                "density": density,
                "target_fps": fps,
                "method": method,
                "trials": len(items),
                "statuses": sorted({x["status"] for x in items}),
                "p50_ms_median": _summarize_metric(items, "frame_interval_p50_ms")["median"],
                "p95_ms_median": _summarize_metric(items, "frame_interval_p95_ms")["median"],
                "p99_ms_median": _summarize_metric(items, "frame_interval_p99_ms")["median"],
                "delivered_fps_median": _summarize_metric(items, "delivered_fps")["median"],
                "gpu_busy_ms_median": _summarize_metric(items, "gpu_busy_per_frame_ms")["median"],
                "missed_rate_median": _summarize_metric(items, "missed_deadline_rate")["median"],
                "phys_footprint_peak_mb_median": _summarize_metric(items, MEMORY_METRIC)["median"],
                "peak_rss_mb_median": _summarize_metric(items, "peak_rss_mb")["median"],
                "upload_bytes_total_median": summarize_samples(uploads)["median"] if uploads else None,
                "command_buffers_per_frame_median": summarize_samples(cbs)["median"] if cbs else None,
                "run_ids": [x["run_id"] for x in items],
            }
        )
    return rows


def _startup_rows(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in runs:
        if r["measurement_method"] == "app_startup":
            grouped.setdefault((r["scenario"], r["scene_density"]), []).append(r)
    rows: list[dict[str, Any]] = []
    for (scenario, density), items in sorted(grouped.items()):
        rows.append(
            {
                "scenario": scenario,
                "density": density,
                "trials": len(items),
                # Which clock measured these trials (compare.startup_clock_source); only rows of
                # one engine-independent source can be set against each other.
                "clock_sources": sorted({startup_clock_source(x) for x in items}),
                "shell_ready_ms": _summarize_metric(items, "startup_shell_ready_ms"),
                "engine_init_ms": _summarize_metric(items, "startup_engine_init_ms"),
                "scene_load_ms": _summarize_metric(items, "startup_scene_load_ms"),
                "first_running_ms": _summarize_metric(items, "startup_first_running_ms"),
                "first_presented_ms": _summarize_metric(items, "startup_first_presented_ms"),
                "interactive_response_ms": _summarize_metric(items, "startup_interactive_response_ms"),
                "phys_footprint_peak_mb": _summarize_metric(items, MEMORY_METRIC),
                "run_ids": [x["run_id"] for x in items],
            }
        )
    return rows


def _idle_rows(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for r in runs:
        if r["measurement_method"] == "app_idle" or (r["metrics"].get("idle_wake_response_ms") is not None):
            m = r["metrics"]
            rows.append(
                {
                    "run_id": r["run_id"],
                    "engine": r["engine"],
                    "scenario": r["scenario"],
                    "density": r["scene_density"],
                    "method": r["measurement_method"],
                    "status": r["status"],
                    "single_engine_zero_submissions": m.get("single_engine_zero_submissions"),
                    "idle_static": m.get("idle_static"),
                    "idle_after_camera_stop": m.get("idle_after_camera_stop"),
                    "idle_after_upload": m.get("idle_after_upload"),
                    "idle_multi_engine_m2": m.get("idle_multi_engine_m2"),
                    "m2_regression_observed": m.get("m2_regression_observed"),
                    "gpu_busy_total_ms": m.get("gpu_busy_total_ms"),
                    "estimated_gpu_frames": m.get("estimated_gpu_frames"),
                    "idle_wake_response_ms": m.get("idle_wake_response_ms"),
                }
            )
    return rows


def active_rust_baseline(out_root: Path, rust_runs: list[dict[str, Any]]) -> str | None:
    """The Rust baseline the report is about: the current build summary's
    (`builds/rust-build-summary.json`) if it has runs, else that of the newest Rust run (run ids
    start with their UTC time). Other baselines' runs get their own tables."""
    present = {str(r.get("baseline_id")) for r in rust_runs}
    try:
        current = json.loads((out_root / "builds" / "rust-build-summary.json").read_text(encoding="utf-8")).get("baseline_id")
    except (OSError, json.JSONDecodeError, AttributeError):
        current = None
    if current in present:
        return str(current)
    newest = max(rust_runs, key=lambda r: str(r["run_id"]), default=None)
    return str(newest["baseline_id"]) if newest else (str(current) if current else None)


def _engine_vs_engine_files(out_root: Path) -> list[dict[str, Any]]:
    """`comparisons/compare-<engine>-<id>-vs-<engine>-<id>-*.json` (`compare --a ... --b ...`)."""
    out: list[dict[str, Any]] = []
    for path in sorted((out_root / "comparisons").glob("compare-*-vs-*.json")):
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(doc, dict) and doc.get("kind") == "engine_vs_engine":
            out.append({"file": path.name, **doc})
    return out


def generate_report(out_root: Path = OUT_ROOT, allow_synthetic: bool = False) -> dict[str, Any]:
    env_file = out_root / "environment" / "doctor.json"
    doctor = json.loads(env_file.read_text(encoding="utf-8")) if env_file.is_file() else {}
    all_runs = load_runs(out_root / "runs", include_synthetic=allow_synthetic)
    size_file = out_root / "builds" / "size-report.json"
    size_data = json.loads(size_file.read_text(encoding="utf-8")) if size_file.is_file() else {}
    gate_spec = json.loads(SUITE_SPEC.read_text(encoding="utf-8"))["visual_equivalence"]

    invalid_runs = [r for r in all_runs if r["status"] == "INVALID"]
    valid_runs = [r for r in all_runs if r["status"] != "INVALID"]

    all_rust_runs = [r for r in valid_runs if r["engine"] == "rust"]
    # No baseline id is special: the report is about the current build's baseline (or the newest
    # run's), every other baseline or candidate with runs gets its own tables.
    active_baseline = active_rust_baseline(out_root, all_rust_runs) or "none"
    other_baselines = sorted({str(r.get("baseline_id")) for r in all_rust_runs} - {active_baseline})
    other_rust_runs = {b: [r for r in all_rust_runs if r.get("baseline_id") == b] for b in other_baselines}
    veq_file = out_root / "comparisons" / equivalence_file_name(active_baseline)

    def gate(scene: str, density: str | None) -> dict[str, Any]:
        return load_visual_gate(veq_file, scene, density, active_baseline, gate_spec)

    gated_scenes = {sc: gate(sc, None) for sc in sorted(gate_spec["scenes"])}
    rust_runs = [r for r in all_rust_runs if r.get("baseline_id") == active_baseline]
    unity_runs = [r for r in valid_runs if r["engine"] == "unity"]

    runs_by_id = {r["run_id"]: r for r in valid_runs}
    rust_summary_rows = _group_engine_runs(rust_runs)
    other_summary_rows = {b: _group_engine_runs(runs) for b, runs in other_rust_runs.items()}
    other_startup_rows = {b: _startup_rows(runs) for b, runs in other_rust_runs.items()}
    unity_summary_rows = _group_engine_runs(unity_runs)
    rust_startup_rows = _startup_rows(rust_runs)
    unity_startup_rows = _startup_rows(unity_runs)
    idle_rows = _idle_rows(rust_runs + unity_runs)

    # Paired render comparison (matched scenario, density, target_fps, measurement_method). Records
    # of same-engine pairs (Rust vs Rust, `run --pair-kind same-engine`) are not part of it, as in
    # `benchmark compare`; they are in section 1b.
    kinds = pair_kinds(all_runs)
    same_engine_ids = {r["run_id"] for r in valid_runs if run_pair_kind(r, kinds) == SAME_ENGINE}
    cross_rust_rows = _group_engine_runs([r for r in rust_runs if r["run_id"] not in same_engine_ids])
    cross_unity_rows = _group_engine_runs([r for r in unity_runs if r["run_id"] not in same_engine_ids])
    u_by_key = {(r["scenario"], r["density"], r["target_fps"], r["method"]): r for r in cross_unity_rows}
    paired_rows: list[dict[str, Any]] = []
    for r_row in cross_rust_rows:
        if r_row["method"] in {"app_startup", "app_idle"}:
            continue
        key = (r_row["scenario"], r_row["density"], r_row["target_fps"], r_row["method"])
        u_row = u_by_key.get(key)
        if not u_row:
            continue
        gpu_imp = (
            relative_improvement(r_row["gpu_busy_ms_median"], u_row["gpu_busy_ms_median"], higher_is_better=False)
            if r_row["gpu_busy_ms_median"] is not None and u_row["gpu_busy_ms_median"] is not None
            else None
        )
        mem_imp = (
            relative_improvement(r_row["phys_footprint_peak_mb_median"], u_row["phys_footprint_peak_mb_median"], higher_is_better=False)
            if r_row["phys_footprint_peak_mb_median"] is not None and u_row["phys_footprint_peak_mb_median"] is not None
            else None
        )
        row_gate = gate(r_row["scenario"], r_row["density"])
        # The same binding check as compare: the gate must come from these runs' builds and scene.
        unbound = gate_binding_problems(
            row_gate,
            [runs_by_id[i] for i in r_row["run_ids"]],
            [runs_by_id[i] for i in u_row["run_ids"]],
        )
        if unbound:
            row_gate = {**row_gate, "status": "MISMATCH", "reason": "gate not bound to these runs: " + "; ".join(unbound)}
        fps_imp = (
            relative_improvement(r_row["delivered_fps_median"], u_row["delivered_fps_median"], higher_is_better=True)
            if r_row["delivered_fps_median"] is not None and u_row["delivered_fps_median"] is not None
            else None
        )
        paired_rows.append(
            {
                "scenario": r_row["scenario"],
                "density": r_row["density"],
                "target_fps": r_row["target_fps"],
                "method": r_row["method"],
                "rust_trials": r_row["trials"],
                "unity_trials": u_row["trials"],
                "rust_fps": r_row["delivered_fps_median"],
                "unity_fps": u_row["delivered_fps_median"],
                "fps_diff": fps_imp,
                "rust_gpu_ms": r_row["gpu_busy_ms_median"],
                "unity_gpu_ms": u_row["gpu_busy_ms_median"],
                "gpu_improvement": gpu_imp,
                "rust_mem_mb": r_row["phys_footprint_peak_mb_median"],
                "unity_mem_mb": u_row["phys_footprint_peak_mb_median"],
                "mem_improvement": mem_imp,
                "visual_gate": row_gate["status"],
                "visual_gate_reason": row_gate["reason"],
                # Only an image-equivalent scene can carry a headline number; these rows are medians
                # of all runs, the paired-trial statistics are comparisons/compare-*.json.
                "headline_valid": row_gate["status"] == "PASS",
            }
        )

    engine_vs_engine = _engine_vs_engine_files(out_root)
    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "synthetic_included": allow_synthetic,
        "active_rust_baseline": active_baseline,
        "other_rust_baselines": {b: len(runs) for b, runs in other_rust_runs.items()},
        "same_engine_pair_run_count": len(same_engine_ids),
        "rust_run_count": len(rust_runs),
        "unity_run_count": len(unity_runs),
        "invalid_run_count": len(invalid_runs),
        "invalid_run_ids": [r["run_id"] for r in invalid_runs],
        "rust_summary_rows": rust_summary_rows,
        "other_rust_summary_rows": other_summary_rows,
        "engine_vs_engine_comparisons": [
            {k: c.get(k) for k in ("file", "a", "b", "scenario", "scene_density", "status", "headline_valid", "reason", "n_pairs")} for c in engine_vs_engine
        ],
        "unity_summary_rows": unity_summary_rows,
        "paired_render_rows": paired_rows,
        "startup_summary_rows": rust_startup_rows,
        "other_startup_summary_rows": other_startup_rows,
        "unity_startup_summary_rows": unity_startup_rows,
        "idle_runs": idle_rows,
        "size_report": size_data,
        "visual_equivalence_file": veq_file.name,
        "visual_equivalence": gated_scenes,
        "headline_valid": bool(paired_rows) and all(r["headline_valid"] for r in paired_rows),
        "blockers": doctor.get("blockers", []),
    }

    reports_dir = out_root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "phase0-summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    md = [
        f"# Unity vs rust-wgpu-3d-engine iOS Benchmark Report ({active_baseline} vs U0)",
        "",
        f"Generated: `{report['generated_utc']}`",
        f"- Rust (`{active_baseline}`) valid/provisional runs: `{len(rust_runs)}`",
        *[f"- Rust (`{b}`) other-baseline runs: `{len(runs)}`" for b, runs in other_rust_runs.items()],
        f"- Rust same-engine pair records (section 1b, not in section 1): `{len(same_engine_ids)}`",
        f"- Unity (`U0`) valid/provisional runs: `{len(unity_runs)}`",
        f"- Invalidated/superseded runs: `{len(invalid_runs)}`",
        "",
        f"## 1. Paired Rendering Comparison (Rust {active_baseline} vs Unity U0)",
        "",
        (
            "**Headline numbers: VALID.** Every row's scene passed the visual-equivalence gate."
            if report["headline_valid"]
            else "**Headline numbers: INVALID.** A row whose visual-equivalence gate is not `PASS` (see section 7) "
            "has no comparable improvement; its improvement columns read `INVALID` or are provisional. Do not cite them."
        ),
        "",
        "Medians of all valid runs per engine; paired-trial statistics with confidence intervals are in `comparisons/compare-*.json` (`benchmark compare`). "
        "Memory is `task_vm_info.phys_footprint` (MiB), the window maximum, on both engines.",
        "",
        "| Scenario | Density | FPS | Method | Visual Gate | Rust / Unity Trials | Rust FPS | Unity FPS | Rust GPU (ms) | Unity GPU (ms) | GPU Improvement (1 - R/U) | Rust Footprint (MiB) | Unity Footprint (MiB) | Footprint Improvement |",
        "|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for pr in paired_rows:
        gpu_imp_s = _improvement_str(pr["gpu_improvement"], pr["rust_gpu_ms"], pr["unity_gpu_ms"])
        mem_imp_s = _improvement_str(pr["mem_improvement"], pr["rust_mem_mb"], pr["unity_mem_mb"])
        if pr["visual_gate"] == "NOT_DEFINED":
            gpu_imp_s, mem_imp_s = f"{gpu_imp_s} (provisional)", f"{mem_imp_s} (provisional)"
        elif not pr["headline_valid"]:
            gpu_imp_s = mem_imp_s = "INVALID"
        md.append(
            f"| {pr['scenario']} | {pr['density']} | {pr['target_fps']} | {pr['method']} | {pr['visual_gate']} | {pr['rust_trials']}/{pr['unity_trials']} | "
            f"{_fmt(pr['rust_fps'], digits=2)} | {_fmt(pr['unity_fps'], digits=2)} | "
            f"{_fmt(pr['rust_gpu_ms'], digits=3)} | {_fmt(pr['unity_gpu_ms'], digits=3)} | {gpu_imp_s} | "
            f"{_fmt(pr['rust_mem_mb'], digits=2)} | {_fmt(pr['unity_mem_mb'], digits=2)} | {mem_imp_s} |"
        )
    if not paired_rows:
        md.append("| _none_ | - | - | - | - | 0/0 | - | - | - | - | NOT_MEASURED | - | - | - |")

    md.extend(
        [
            "",
            "## 1b. Engine vs Engine (same engine, two builds)",
            "",
            "Paired trials of two builds of one engine (`benchmark run --pair-kind same-engine`, `benchmark compare --a rust:<id> --b rust:<id>`). "
            "Not a Rust-vs-Unity result: there is no image gate between two builds of one engine. Improvement is B's against A.",
            "",
            "| A | B | Scenario | Density | Pairs | Status | GPU A / B med (ms) | GPU Improvement of B | FPS A / B med | Reason | File |",
            "|---|---|---|---|---:|---|---|---:|---|---|---|",
        ]
    )
    for c in engine_vs_engine:
        gpu = (c.get("metrics") or {}).get("gpu_busy_per_frame_ms") or {}
        fps = (c.get("metrics") or {}).get("delivered_fps") or {}
        imp = gpu.get("improvement")
        imp_s = f"{imp * 100:+.1f}%" if isinstance(imp, (int, float)) else "-"
        if c.get("status") != "PASS" and imp_s != "-":
            imp_s = f"{imp_s} ({c.get('status')}, not a result)"
        md.append(
            f"| `{c.get('a')}` | `{c.get('b')}` | {c.get('scenario', '-')} | {c.get('scene_density', '-')} | {c.get('n_pairs', 0)} | {c.get('status')} | "
            f"{_fmt(gpu.get('a_median'), digits=3)} / {_fmt(gpu.get('b_median'), digits=3)} | {imp_s} | "
            f"{_fmt(fps.get('a_median'), digits=2)} / {_fmt(fps.get('b_median'), digits=2)} | {c.get('reason')} | `{c['file']}` |"
        )
    if not engine_vs_engine:
        md.append("| _none_ | - | - | - | 0 | NOT_MEASURED | - | - | - | - | - |")

    def _emit_engine_table(title: str, rows: list[dict[str, Any]]) -> None:
        md.extend(
            [
                "",
                f"## {title}",
                "",
                "| Scenario | Density | Target FPS | Method | Trials | Status | Delivered FPS (med) | Display-Link Interval p50 / p95 / p99 (ms) | GPU Busy / Frame (ms) | CB/Frame | Upload Bytes (med) | Phys Footprint Peak (MiB) |",
                "|---|---|---:|---|---:|---|---:|---|---:|---:|---:|---:|",
            ]
        )
        r_rows = [r for r in rows if r["method"] not in {"app_startup", "app_idle"}]
        for row in r_rows:
            intervals = f"{_fmt(row['p50_ms_median'], digits=2)} / {_fmt(row['p95_ms_median'], digits=2)} / {_fmt(row['p99_ms_median'], digits=2)}"
            md.append(
                f"| {row['scenario']} | {row['density']} | {row['target_fps']} | {row['method']} | {row['trials']} | "
                f"{','.join(row['statuses'])} | {_fmt(row['delivered_fps_median'], digits=2)} | {intervals} | "
                f"{_fmt(row['gpu_busy_ms_median'], digits=3)} | {_fmt(row['command_buffers_per_frame_median'], digits=2)} | "
                f"{_fmt(row['upload_bytes_total_median'], digits=0)} | {_fmt(row['phys_footprint_peak_mb_median'], digits=2)} |"
            )
        if not r_rows:
            md.append("| _none_ | - | - | - | 0 | NOT_MEASURED | - | - | - | - | - | - |")

    _emit_engine_table(f"2. Rust {active_baseline} Rendering Performance", rust_summary_rows)
    for b, rows in other_summary_rows.items():
        _emit_engine_table(f"2b. Rust {b} Rendering Performance (other baseline)", rows)
    _emit_engine_table("3. Unity U0 Rendering Performance", unity_summary_rows)

    md.extend(
        [
            "",
            "## 4. Startup Performance Decomposition",
            "",
            "Rust `B1` and later coalesce continuous-mode scene edits to the next display-link tick (CHANGELOG item B5), so `Interactive Nudge` includes that wait; "
            "do not compare it with `B0`.",
            "",
            "Times are from the process start when the clock is `process_start_to_*` (both engines, METHODOLOGY.md section 4); rows with another or an `unknown` clock "
            "(records from before the common clock) are not comparable across engines. `benchmark compare --kind startup` refuses records whose clocks differ.",
            "",
            "| Engine | Scenario | Density | Trials | Clock | Shell Ready med/p95 (ms) | Engine Init med (ms) | Scene Load med (ms) | First Running med (ms) | First Presented med/p95 (ms) | Interactive Nudge med (ms) | Phys Footprint (MiB) |",
            "|---|---|---|---:|---|---|---:|---:|---:|---|---:|---:|",
        ]
    )
    startup_groups = [(f"Rust {active_baseline}", rust_startup_rows)]
    for b, srows in other_startup_rows.items():
        if srows:
            startup_groups.append((f"Rust {b}", srows))
    startup_groups.append(("Unity U0", unity_startup_rows))
    for eng_label, srows in startup_groups:
        for sr in srows:
            shell_s = f"{_fmt(sr['shell_ready_ms']['median'], digits=2)} / {_fmt(sr['shell_ready_ms']['p95'], digits=2)}"
            pres_s = f"{_fmt(sr['first_presented_ms']['median'], digits=2)} / {_fmt(sr['first_presented_ms']['p95'], digits=2)}"
            md.append(
                f"| {eng_label} | {sr['scenario']} | {sr['density']} | {sr['trials']} | {', '.join(sr['clock_sources'])} | {shell_s} | "
                f"{_fmt(sr['engine_init_ms']['median'], digits=2)} | {_fmt(sr['scene_load_ms']['median'], digits=2)} | "
                f"{_fmt(sr['first_running_ms']['median'], digits=2)} | {pres_s} | "
                f"{_fmt(sr['interactive_response_ms']['median'], digits=2)} | {_fmt(sr['phys_footprint_peak_mb']['median'], digits=2)} |"
            )

    md.extend(
        [
            "",
            "## 5. On-Demand Idle & M2 Regression Verification",
            "",
            "| Run ID | Engine | Scenario | Density | Method | Status | Single Zero Sub | Static | After Cam | After Upload | M2 (CB/Pres) | GPU Busy Total (ms) / Est Frames | Wake Response (ms) |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---:|",
        ]
    )
    for ir in idle_rows:
        st = ir.get("idle_static") or {}
        ac = ir.get("idle_after_camera_stop") or {}
        au = ir.get("idle_after_upload") or {}
        m2 = ir.get("idle_multi_engine_m2") or {}
        gpu_s = f"{_fmt(ir.get('gpu_busy_total_ms'), digits=3)} / {_fmt(ir.get('estimated_gpu_frames'))}" if ir.get("gpu_busy_total_ms") is not None else "N/A"
        md.append(
            f"| `{ir['run_id']}` | {ir['engine']} | {ir['scenario']} | {ir['density']} | {ir['method']} | {ir['status']} | "
            f"{_fmt(ir['single_engine_zero_submissions'])} | "
            f"{st.get('buffers_committed_delta', '-')}/{st.get('presented_delta', '-')} | "
            f"{ac.get('buffers_committed_delta', '-')}/{ac.get('presented_delta', '-')} | "
            f"{au.get('buffers_committed_delta', '-')}/{au.get('presented_delta', '-')} | "
            f"{m2.get('buffers_committed_delta', '-')}/{m2.get('presented_delta', '-')} | "
            f"{gpu_s} | {_fmt(ir['idle_wake_response_ms'], digits=2)} |"
        )
    if not idle_rows:
        md.append("| _none_ | - | - | - | - | NOT_MEASURED | - | - | - | - | - | - | - |")

    md.extend(["", "## 6. Binary Size & App Thinning", ""])
    shell_s00 = size_data.get("rust_shell_s00", {})
    full_s = size_data.get("rust_bench_full", {})
    thin_shell = (size_data.get("thinning_shell_s00", {}).get("variants") or [{}])[0]
    thin_full = ((size_data.get("thinning_bench_full") or size_data.get("thinning_full") or {}).get("variants") or [{}])[0]
    u0_size = size_data.get("unity_u0", {})
    u_shell = u0_size.get("unity_shell_s00", {})
    u_full = u0_size.get("unity_bench_full", {})
    u_thin_shell = ((u0_size.get("thinning_shell_s00") or {}).get("variants") or [{}])[0]
    u_thin_full = ((u0_size.get("thinning_bench_full") or {}).get("variants") or [{}])[0]
    if shell_s00.get("exists") or full_s.get("exists") or u_full.get("exists"):
        md.extend(
            [
                "| Engine & Variant | Executable / Code Binaries (MiB) | Bundle Without Assets (MiB) | Assets (MiB) | Total Bundle (MiB) | App Thinning Reported Size |",
                "|---|---:|---:|---:|---:|---|",
                f"| Rust S00 (`WGPU3DBenchShell`) | {_fmt(shell_s00.get('executable_mib'))} | {_fmt(shell_s00.get('app_without_assets_mib'))} | {_fmt(shell_s00.get('generated_assets_mib'))} | {_fmt(shell_s00.get('total_bundle_mib'))} | `{thin_shell.get('raw_app_size', 'NOT_MEASURED')}` |",
                f"| Rust Full (`WGPU3DBench`) | {_fmt(full_s.get('executable_mib'))} | {_fmt(full_s.get('app_without_assets_mib'))} | {_fmt(full_s.get('generated_assets_mib'))} | {_fmt(full_s.get('total_bundle_mib'))} | `{thin_full.get('raw_app_size', 'NOT_MEASURED')}` |",
                f"| Unity S00 (`UnityBenchShell`) | {_fmt(u_shell.get('code_binaries_mib'))} | {_fmt(u_shell.get('app_without_assets_mib'))} | {_fmt(u_shell.get('generated_assets_mib'))} | {_fmt(u_shell.get('total_bundle_mib'))} | `{u_thin_shell.get('raw_app_size', 'NOT_MEASURED')}` |",
                f"| Unity Full (`UnityBench`) | {_fmt(u_full.get('code_binaries_mib'))} | {_fmt(u_full.get('app_without_assets_mib'))} | {_fmt(u_full.get('generated_assets_mib'))} | {_fmt(u_full.get('total_bundle_mib'))} | `{u_thin_full.get('raw_app_size', 'NOT_MEASURED')}` |",
            ]
        )

    md.extend(["", "## 7. Visual Equivalence Validation", "", f"Gate file: `comparisons/{veq_file.name}` (`benchmark validate-images`).", ""])
    for sc, g in gated_scenes.items():
        detail = f", checkpoints=`{g.get('count')}/{g.get('expected_checkpoints')}`" if g.get("count") is not None else ""
        md.append(f"- `{sc}`: gate=`{g['status']}`{detail}: {g['reason']}")
        b = g.get("binding")
        if b:
            rb, ub = b.get("rust_build") or {}, b.get("unity_build") or {}
            md.append(
                f"  - bound to Rust `{str(rb.get('git_sha'))[:12]}` `{rb.get('xcframework_profile')}` (engine dirty: `{rb.get('engine_dirty')}`, "
                f"XCFramework verified: `{rb.get('xcframework_verified')}`), Unity `{ub.get('engine_version')}` build `{str(ub.get('build_id'))[:12]}`, "
                f"scene manifest `{str(b.get('scene_manifest_hash'))[:12]}`; runs of other builds or scenes are not covered"
            )
            cap = b.get("rust_capture") or {}
            ucap = b.get("unity_capture") or {}
            md.append(
                f"  - Rust screenshots captured by `{cap.get('method', 'unknown')}` (`{cap.get('method_kind') or capture_method_kind(cap.get('method'))}`, "
                f"{cap.get('configuration', 'unknown')}) app `{str(cap.get('app_fingerprint', 'unknown'))[:12]}`; gated Rust app "
                f"`{str(rb.get('app_fingerprint', 'unknown'))[:12]}`; Unity screenshots by `{ucap.get('method', 'unknown')}` (`{ucap.get('method_kind', 'unknown')}`)"
            )

    if invalid_runs:
        md.extend(["", "## 8. Invalidated / Superseded Runs (Excluded from Aggregates)", ""])
        for ir in invalid_runs:
            md.append(f"- `{ir['run_id']}` ({ir['engine']} / {ir['scenario']} / {ir['measurement_method']}): {'; '.join(ir.get('errors', []))}")

    md.extend(["", "## 9. Blockers", ""])
    for b in report["blockers"]:
        md.append(f"- {b}")

    (reports_dir / "phase0-report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Phase 0 benchmark report.")
    parser.add_argument("--out-root", type=Path, default=OUT_ROOT)
    parser.add_argument("--allow-synthetic", action="store_true")
    args = parser.parse_args()
    rep = generate_report(out_root=args.out_root, allow_synthetic=args.allow_synthetic)
    print(f"Wrote report to {args.out_root / 'reports' / 'phase0-report.md'} ({rep['rust_run_count']} rust runs, {rep['unity_run_count']} unity runs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
