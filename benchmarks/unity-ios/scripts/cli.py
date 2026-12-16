"""Unified CLI entry point for the Unity vs rust-wgpu-3d-engine iOS benchmark suite."""

from __future__ import annotations

import argparse
import json
import sys
import unittest
import uuid
from datetime import datetime, timezone
from pathlib import Path

BENCH_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = BENCH_ROOT.parents[1]
OUT_ROOT = REPO_ROOT / "out" / "unity-ios-phase0"
SUITE_SPEC = BENCH_ROOT / "shared" / "manifests" / "suite-spec.json"


def load_suite_spec() -> dict:
    return json.loads(SUITE_SPEC.read_text(encoding="utf-8"))

for sub in (
    BENCH_ROOT / "shared" / "generators",
    BENCH_ROOT / "scripts" / "environment",
    BENCH_ROOT / "scripts" / "build",
    BENCH_ROOT / "scripts" / "deploy",
    BENCH_ROOT / "scripts" / "capture",
    BENCH_ROOT / "scripts" / "analysis",
    BENCH_ROOT / "scripts" / "reporting",
):
    if str(sub) not in sys.path:
        sys.path.insert(0, str(sub))

import build_rust_ios  # noqa: E402
import build_unity_ios  # noqa: E402
import compare  # noqa: E402
import deploy_ios  # noqa: E402
import doctor  # noqa: E402
import generate_report  # noqa: E402
import generate_scenes  # noqa: E402
import image_compare  # noqa: E402
import run_size  # noqa: E402
import validate_scenes  # noqa: E402


def cmd_doctor(_args: argparse.Namespace) -> int:
    audit = doctor.run_doctor(save=True)
    print(json.dumps(audit, indent=2))
    return 0


def cmd_generate_scenes(args: argparse.Namespace) -> int:
    out_dir = args.out or (OUT_ROOT / "manifests")
    entries = generate_scenes.generate_all(out_dir, only_mvb=args.mvb_only)
    print(f"Generated {len(entries)} scene manifests in {out_dir}")
    return 0


def cmd_validate_scenes(args: argparse.Namespace) -> int:
    root = args.root or (OUT_ROOT / "manifests")
    count, errs = validate_scenes.validate_all(root)
    if errs:
        for e in errs:
            print(f"ERROR: {e}", file=sys.stderr)
        return 1
    print(f"Validated {count} scene manifests in {root}: OK")
    return 0


def cmd_build(args: argparse.Namespace) -> int:
    if args.target == "rust-ios":
        sys.argv = ["build_rust_ios.py"]
        if args.skip_xcframework:
            sys.argv.append("--skip-xcframework")
        if args.allow_unverified_xcframework:
            sys.argv.append("--allow-unverified-xcframework")
        if args.ios_only:
            sys.argv.append("--ios-only")
        if args.no_archive:
            sys.argv.append("--no-archive")
        if args.profile:
            sys.argv.extend(["--profile", args.profile])
        if args.baseline_id:
            sys.argv.extend(["--baseline-id", args.baseline_id])
        return build_rust_ios.main()
    if args.target == "unity-ios":
        sys.argv = ["build_unity_ios.py", "--renderer-variant", args.renderer_variant]
        if args.allow_any_unity_version:
            sys.argv.append("--allow-any-unity-version")
        if args.prepare_only:
            sys.argv.append("--prepare-only")
        if args.skip_unity_export:
            sys.argv.append("--skip-unity-export")
        if args.no_archive:
            sys.argv.append("--no-archive")
        return build_unity_ios.main()
    print(f"Unknown build target: {args.target}", file=sys.stderr)
    return 2


def cmd_deploy(args: argparse.Namespace) -> int:
    if args.engine == "unity":
        targets = []
        if args.scheme in ("all", "UnityBenchShell", "WGPU3DBenchShell"):
            shell_app = deploy_ios.discover_unity_app(shell=True)
            if shell_app:
                targets.append(("UnityBenchShell", shell_app))
        if args.scheme in ("all", "UnityBench", "WGPU3DBench"):
            full_app = deploy_ios.discover_unity_app(shell=False)
            if full_app:
                targets.append(("UnityBench", full_app))
        if not targets:
            print("BLOCKED: Unity iOS apps not built yet. Run `benchmark build unity-ios` first.", file=sys.stderr)
            return 3
        for label, app_path in targets:
            deploy_ios.deploy_app(app_path)
            print(f"Deployed {label} ({app_path.name})")
        return 0
    derived = OUT_ROOT / "builds" / "DerivedData" / "Build" / "Products" / "Release-iphoneos"
    schemes = ["WGPU3DBenchShell", "WGPU3DBench"] if args.scheme == "all" else [args.scheme]
    for scheme in schemes:
        deploy_ios.deploy_app(derived / f"{scheme}.app")
        print(f"Deployed {scheme}.app")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    fn = deploy_ios.run_unity_device if args.engine == "unity" else deploy_ios.run_rust_device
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
        trial=_trial_arg(args.pair_id, args.pair_order, args.engine),
    )
    print(json.dumps(rec, indent=2))
    return 0 if rec["status"] in {"PASS", "PROVISIONAL"} else 1


def _trial_arg(pair_id: str | None, order: str | None, engine: str) -> dict | None:
    if not pair_id:
        return None
    order = order or "AB"
    first = "rust" if order == "AB" else "unity"
    return {"pair_id": pair_id, "order": order, "position": 1 if engine == first else 2}


def cmd_run_pairs(args: argparse.Namespace) -> int:
    """Paired trials in alternating AB/BA order (A = Rust, B = Unity), each pair with its own id."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    pairs = []
    worst = 0
    for i in range(args.trials):
        order = "AB" if i % 2 == 0 else "BA"
        pair_id = f"{stamp}-{args.scene}-{args.density}-p{i + 1:02d}-{uuid.uuid4().hex[:4]}"
        engines = ["rust", "unity"] if order == "AB" else ["unity", "rust"]
        recs = {}
        for engine in engines:
            fn = deploy_ios.run_unity_device if engine == "unity" else deploy_ios.run_rust_device
            recs[engine] = fn(
                scenario=args.scene,
                density=args.density,
                mode="bench",
                target_fps=args.target_fps,
                msaa=args.msaa,
                warmup_s=args.warmup,
                settle_s=args.settle,
                measure_s=args.measure,
                with_metal_trace=args.metal_trace,
                with_time_profiler=args.time_profiler,
                trial=_trial_arg(pair_id, order, engine),
            )
            if recs[engine]["status"] not in {"PASS", "PROVISIONAL"}:
                worst = 1
        pairs.append({"pair_id": pair_id, "order": order, "rust": recs["rust"]["run_id"], "unity": recs["unity"]["run_id"]})
    print(json.dumps({"pairs": pairs}, indent=2))
    return worst


def gate_build_identities(
    baseline: str,
    rust_summary: Path | None = None,
    unity_summary: Path | None = None,
) -> tuple[dict, dict, list[str]]:
    """Identities of the builds whose screenshots a gate compares, from the build summaries as they
    are when `validate-images` runs (so capture the checkpoints and run it before rebuilding).

    A Rust summary of another baseline is an error: `--baseline` must name the build that took the
    screenshots. A summary that cannot identify a build gives an unknown identity (with a warning);
    such a gate binds nothing, so no comparison can use it."""
    warnings: list[str] = []
    try:
        summary = deploy_ios.load_rust_build_info(rust_summary or deploy_ios.BUILD_SUMMARY_PATH)
    except (RuntimeError, OSError, json.JSONDecodeError) as exc:
        summary = None
        warnings.append(f"Rust build not identified ({exc}); this gate cannot unlock any comparison")
    if summary is not None and summary["baseline_id"] != baseline:
        raise RuntimeError(f"the Rust build summary is for {summary['baseline_id']}, not --baseline {baseline}")
    rust_build = image_compare.rust_build_identity(deploy_ios.rust_build_info(summary) if summary else None)
    unity_info = deploy_ios.unity_build_info(shell=False, summary_path=unity_summary or deploy_ios.UNITY_SUMMARY_PATH)
    unity_build = image_compare.unity_build_identity(unity_info)
    if unity_build["build_id"] == image_compare.UNKNOWN:
        warnings.append("Unity build not identified (unity-build-summary.json has no app_fingerprint; rebuild Unity); this gate cannot unlock any comparison")
    return rust_build, unity_build, warnings


def cmd_validate_images(args: argparse.Namespace) -> int:
    spec = load_suite_spec()["visual_equivalence"]
    baseline = args.baseline
    rust_dir = args.rust_shots or (OUT_ROOT / "runs" / f"checkpoints-{baseline.lower()}" / "screenshots")
    unity_dir = args.unity_shots or (OUT_ROOT / "runs" / "checkpoints-u0" / "screenshots")
    if args.rust_xcresult:
        names = image_compare.export_xcresult_checkpoints(args.rust_xcresult, rust_dir, OUT_ROOT / "comparisons" / ".xcresult-export")
        print(f"Exported {len(names)} Rust checkpoint screenshots to {rust_dir}")
    out_path = OUT_ROOT / "comparisons" / image_compare.equivalence_file_name(baseline)
    try:
        rust_build, unity_build, warnings = gate_build_identities(baseline)
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    for warning in warnings:
        print(f"WARNING: {warning}", file=sys.stderr)
    hashes = {
        scene: image_compare.scene_manifest_hash(OUT_ROOT / "manifests", scene, str(entry["density"]))
        for scene, entry in spec["scenes"].items()
    }
    doc = image_compare.validate_images(
        rust_dir,
        unity_dir,
        spec,
        rust_baseline=baseline,
        diffs_dir=OUT_ROOT / "comparisons" / f"diffs-{baseline.lower()}",
        path_root=REPO_ROOT,
        rust_build=rust_build,
        unity_build=unity_build,
        manifest_hashes=hashes,
    )
    errors = image_compare.validate_equivalence_document(doc)
    if errors:
        print("ERROR: produced an invalid document: " + "; ".join(errors), file=sys.stderr)
        return 2
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    for scene, entry in doc["scenes"].items():
        print(f"{scene} {entry['density']}: {entry['status']} ({entry['passed']}/{entry['expected_checkpoints']} pass; {entry['reason']})")
    print(f"Visual equivalence {doc['status']}: {out_path}")
    return 0 if doc["status"] == "PASS" else 1


def cmd_compare(args: argparse.Namespace) -> int:
    runs = [r for r in compare.load_runs(OUT_ROOT / "runs") if r["status"] != "INVALID"]
    non_render_methods = {"app_startup", "app_idle", "app_checkpoints"}
    rust_candidates = [
        r
        for r in runs
        if r["engine"] == "rust"
        and r["scenario"] == args.scene
        and (args.density is None or r["scene_density"] == args.density)
        and r.get("render_settings", {}).get("render_mode", "continuous") == "continuous"
        and r.get("measurement_method") not in non_render_methods
        and int(r.get("render_settings", {}).get("target_fps", 60)) == args.target_fps
    ]
    chosen_baseline = args.baseline
    if chosen_baseline == "auto":
        chosen_baseline = "B1" if any(r.get("baseline_id") == "B1" for r in rust_candidates) else "B0"
    rust_runs = [r for r in rust_candidates if r.get("baseline_id") == chosen_baseline]
    unity_runs = [
        r
        for r in runs
        if r["engine"] == "unity"
        and r.get("baseline_id") == "U0"
        and r["scenario"] == args.scene
        and (args.density is None or r["scene_density"] == args.density)
        and r.get("render_settings", {}).get("render_mode", "continuous") == "continuous"
        and r.get("measurement_method") not in non_render_methods
        and int(r.get("render_settings", {}).get("target_fps", 60)) == args.target_fps
    ]
    if args.method:
        rust_runs = [r for r in rust_runs if r.get("measurement_method") == args.method]
        unity_runs = [r for r in unity_runs if r.get("measurement_method") == args.method]
    gate_spec = load_suite_spec()["visual_equivalence"]
    eq_file = OUT_ROOT / "comparisons" / image_compare.equivalence_file_name(chosen_baseline)
    gate = image_compare.load_visual_gate(eq_file, args.scene, args.density, chosen_baseline, gate_spec)
    comp = compare.compare_paired_runs(rust_runs, unity_runs, visual_gate=gate)
    comp["rust_baseline"] = chosen_baseline
    comp["target_fps"] = args.target_fps
    suffix = f"-{args.density}" if args.density else ""
    fps_suffix = "" if args.target_fps == 60 else f"-{args.target_fps}fps"
    out_path = OUT_ROOT / "comparisons" / f"compare-{args.scene}{suffix}{fps_suffix}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(comp, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(comp, indent=2))
    if not comp["headline_valid"]:
        print(f"NOT A HEADLINE RESULT: {comp['status']}: {comp['reason']}", file=sys.stderr)
    return 0 if comp["status"] in {"PASS", "PROVISIONAL"} else (3 if comp["status"] == "BLOCKED" else 1)


def cmd_startup(args: argparse.Namespace) -> int:
    fn = deploy_ios.run_unity_device if args.engine == "unity" else deploy_ios.run_rust_device
    results = []
    for _ in range(args.trials):
        results.append(
            fn(
                scenario=args.scene,
                density=args.density,
                mode="startup",
                target_fps=60,
                warmup_s=0.0,
                settle_s=0.0,
                measure_s=3.0,
            )
        )
    print(json.dumps({"trials": len(results), "runs": [r["run_id"] for r in results]}, indent=2))
    return 0


def cmd_size(_args: argparse.Namespace) -> int:
    rep = run_size.collect_size_report(OUT_ROOT)
    print(json.dumps(rep, indent=2))
    return 0


def cmd_idle(args: argparse.Namespace) -> int:
    fn = deploy_ios.run_unity_device if args.engine == "unity" else deploy_ios.run_rust_device
    kwargs: dict[str, object] = {
        "scenario": args.scene,
        "density": args.density,
        "mode": "idle",
        "target_fps": 60,
        "warmup_s": 1.0,
        "settle_s": 1.0,
        "measure_s": 5.0,
    }
    if args.engine == "rust":
        kwargs["multi_engine_idle"] = True
    elif args.metal_trace:
        kwargs["with_metal_trace"] = True
    rec = fn(**kwargs)  # type: ignore[arg-type]
    print(json.dumps(rec, indent=2))
    return 0 if rec["status"] in {"PASS", "PROVISIONAL"} else 1


def cmd_energy(_args: argparse.Namespace) -> int:
    status = {
        "status": "BLOCKED",
        "reason": "Whole-device Power Profiler requires wired USB and MagSafe disconnected (charging reports 0 system power) and a paired Unity U0 build for comparison.",
    }
    print(json.dumps(status, indent=2))
    return 3


def cmd_report(args: argparse.Namespace) -> int:
    rep = generate_report.generate_report(out_root=OUT_ROOT, allow_synthetic=args.allow_synthetic)
    print(f"Report written to {OUT_ROOT / 'reports' / 'phase0-report.md'} (rust={rep['rust_run_count']}, unity={rep['unity_run_count']})")
    return 0


def cmd_test(_args: argparse.Namespace) -> int:
    loader = unittest.TestLoader()
    suite = loader.discover(str(BENCH_ROOT / "tests"), pattern="test_*.py")
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="benchmark", description="rust-wgpu-3d-engine vs Unity URP iOS Benchmark Suite")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("doctor").set_defaults(func=cmd_doctor)

    gs = sub.add_parser("generate-scenes")
    gs.add_argument("--out", type=Path, default=None)
    gs.add_argument("--mvb-only", action="store_true")
    gs.set_defaults(func=cmd_generate_scenes)

    vs = sub.add_parser("validate-scenes")
    vs.add_argument("--root", type=Path, default=None)
    vs.set_defaults(func=cmd_validate_scenes)

    bd = sub.add_parser("build")
    bd.add_argument("target", choices=["rust-ios", "unity-ios"])
    bd.add_argument("--skip-xcframework", action="store_true", help="Reuse the XCFramework on disk; refused unless its stamp ties it to HEAD")
    bd.add_argument(
        "--allow-unverified-xcframework",
        action="store_true",
        help="With --skip-xcframework: accept an XCFramework not tied to HEAD (the build and its runs are PROVISIONAL)",
    )
    bd.add_argument("--ios-only", action="store_true")
    bd.add_argument("--no-archive", action="store_true")
    bd.add_argument("--renderer-variant", choices=["forward", "forward_plus"], default="forward")
    bd.add_argument("--allow-any-unity-version", action="store_true")
    bd.add_argument("--prepare-only", action="store_true")
    bd.add_argument("--skip-unity-export", action="store_true")
    bd.add_argument("--profile", default=None, help="Cargo profile for build-xcframework.sh (default: its --release profile)")
    bd.add_argument(
        "--baseline-id",
        choices=["B0", "B1"],
        default=None,
        help="Label a HEAD that is not the registered commit; accepted only if its engine inputs are identical to that commit's",
    )
    bd.set_defaults(func=cmd_build)

    dp = sub.add_parser("deploy")
    dp.add_argument("--engine", choices=["rust", "unity"], default="rust")
    dp.add_argument(
        "--scheme",
        choices=["all", "WGPU3DBench", "WGPU3DBenchShell", "UnityBench", "UnityBenchShell"],
        default="all",
    )
    dp.set_defaults(func=cmd_deploy)

    rn = sub.add_parser("run")
    rn.add_argument("--scene", required=True)
    rn.add_argument("--density", default="default")
    rn.add_argument("--engine", choices=["rust", "unity"], required=True)
    rn.add_argument("--mode", choices=["bench", "startup", "idle", "checkpoints"], default="bench")
    rn.add_argument("--target-fps", type=int, choices=[60, 120], default=60)
    rn.add_argument("--msaa", type=int, choices=[1, 4], default=4)
    rn.add_argument("--warmup", type=float, default=2.0)
    rn.add_argument("--settle", type=float, default=1.0)
    rn.add_argument("--measure", type=float, default=6.0)
    rn.add_argument("--metal-trace", action="store_true")
    rn.add_argument("--time-profiler", action="store_true")
    rn.add_argument("--pair-id", default=None, help="Trial pair id shared with the other engine's run (see run-pairs)")
    rn.add_argument("--pair-order", choices=["AB", "BA"], default=None, help="Order of the pair: AB = Rust first")
    rn.set_defaults(func=cmd_run)

    rp2 = sub.add_parser("run-pairs", help="Paired Rust/Unity bench trials in alternating AB/BA order")
    rp2.add_argument("--scene", required=True)
    rp2.add_argument("--density", default="default")
    rp2.add_argument("--trials", type=int, default=5)
    rp2.add_argument("--target-fps", type=int, choices=[60, 120], default=60)
    rp2.add_argument("--msaa", type=int, choices=[1, 4], default=4)
    rp2.add_argument("--warmup", type=float, default=2.0)
    rp2.add_argument("--settle", type=float, default=1.0)
    rp2.add_argument("--measure", type=float, default=6.0)
    rp2.add_argument("--metal-trace", action="store_true")
    rp2.add_argument("--time-profiler", action="store_true")
    rp2.set_defaults(func=cmd_run_pairs)

    vi = sub.add_parser("validate-images", help="Cross-engine visual-equivalence gate from checkpoint screenshots")
    vi.add_argument("--baseline", choices=["B0", "B1"], default="B1")
    vi.add_argument("--rust-shots", type=Path, default=None, help="Rust checkpoint PNGs (default: runs/checkpoints-<baseline>/screenshots)")
    vi.add_argument("--unity-shots", type=Path, default=None, help="Unity checkpoint PNGs (default: runs/checkpoints-u0/screenshots)")
    vi.add_argument("--rust-xcresult", type=Path, default=None, help="Export the Rust PNGs from this CheckpointCaptureUITests result bundle first")
    vi.set_defaults(func=cmd_validate_images)

    cp = sub.add_parser("compare")
    cp.add_argument("--scene", required=True)
    cp.add_argument("--density", default=None)
    cp.add_argument("--target-fps", type=int, choices=[60, 120], default=60)
    cp.add_argument("--baseline", choices=["auto", "B0", "B1"], default="auto")
    cp.add_argument("--method", default=None, help="Only runs of this measurement_method (e.g. xctrace_metal_system_trace)")
    cp.set_defaults(func=cmd_compare)

    st = sub.add_parser("startup")
    st.add_argument("--scene", default="S09")
    st.add_argument("--density", default="1x")
    st.add_argument("--engine", choices=["rust", "unity"], default="rust")
    st.add_argument("--trials", type=int, default=5)
    st.set_defaults(func=cmd_startup)

    sub.add_parser("size").set_defaults(func=cmd_size)

    idl = sub.add_parser("idle")
    idl.add_argument("--scene", default="S09")
    idl.add_argument("--density", default="1x")
    idl.add_argument("--engine", choices=["rust", "unity"], default="rust")
    idl.add_argument("--metal-trace", action="store_true")
    idl.set_defaults(func=cmd_idle)

    sub.add_parser("energy").set_defaults(func=cmd_energy)

    rp = sub.add_parser("report")
    rp.add_argument("--allow-synthetic", action="store_true")
    rp.set_defaults(func=cmd_report)

    sub.add_parser("test").set_defaults(func=cmd_test)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
