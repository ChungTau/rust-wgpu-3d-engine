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

import baselines  # noqa: E402
import unity_variants  # noqa: E402
import build_rust_ios  # noqa: E402
import build_unity_ios  # noqa: E402
import compare  # noqa: E402
import deploy_ios  # noqa: E402
import doctor  # noqa: E402
import energy  # noqa: E402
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
        if args.candidate:
            sys.argv.extend(["--candidate", args.candidate])
        if args.allow_provisioning_updates:
            sys.argv.append("--allow-provisioning-updates")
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
        if args.allow_provisioning_updates:
            sys.argv.append("--allow-provisioning-updates")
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
            # Every renderer variant's benchmark app that was built, each under its own bundle id.
            for variant in deploy_ios.built_unity_variants() or [unity_variants.FORWARD]:
                full_app = deploy_ios.discover_unity_app(shell=False, variant=variant)
                if full_app:
                    targets.append((f"UnityBench ({variant})", full_app))
        if not targets:
            print("BLOCKED: Unity iOS apps not built yet. Run `benchmark build unity-ios` first.", file=sys.stderr)
            return 3
        udid = deploy_ios.discover_available_device_udid()
        for label, app_path in targets:
            bundle_id = (
                deploy_ios.UNITY_SHELL_BUNDLE_ID
                if label == "UnityBenchShell"
                else deploy_ios.unity_bench_bundle_id(label.split("(")[1].rstrip(")"))
            )
            deploy_ios.deploy_app(app_path, udid=udid, bundle_id=bundle_id)
            print(f"Deployed {label} ({app_path.name})")
        return 0
    derived = OUT_ROOT / "builds" / "DerivedData" / "Build" / "Products" / "Release-iphoneos"
    schemes = ["WGPU3DBenchShell", "WGPU3DBench"] if args.scheme == "all" else [args.scheme]
    try:
        summary = deploy_ios.load_rust_build_info()
    except (RuntimeError, OSError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    udid = deploy_ios.discover_available_device_udid()
    for scheme in schemes:
        app_path = derived / f"{scheme}.app"
        problem = deploy_ios.rust_app_mismatch(summary, scheme, app_path)
        if problem:
            # The runs are labelled with the summary's app fingerprint; installing another app
            # would make the records (and the gate binding) name the wrong app.
            print(f"ERROR: {problem}", file=sys.stderr)
            return 2
        bundle_id = deploy_ios.RUST_BUNDLE_ID if scheme == deploy_ios.RUST_BENCH_APP else deploy_ios.SHELL_BUNDLE_ID
        # With the bench app, a UI-test runner of another build is stale too (it breaks capture).
        runner = {deploy_ios.RUST_UITEST_RUNNER_BUNDLE_ID: build_rust_ios.app_fingerprint(derived / f"{deploy_ios.RUST_UITEST_RUNNER_APP}.app")} if bundle_id == deploy_ios.RUST_BUNDLE_ID else {}
        deploy_ios.deploy_app(app_path, udid=udid, bundle_id=bundle_id, also_expected=runner)
        print(f"Deployed {scheme}.app")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    try:
        trial = _trial_arg(args.pair_id, args.pair_order, args.engine, args.pair_kind, args.pair_side)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    fn = deploy_ios.run_unity_device if args.engine == "unity" else deploy_ios.run_rust_device
    extra = {"renderer_variant": args.unity_renderer_variant} if args.engine == "unity" and args.unity_renderer_variant else {}
    if args.engine != "unity" and args.unity_renderer_variant:
        print("ERROR: --unity-renderer-variant is for --engine unity", file=sys.stderr)
        return 2
    try:
        rec = fn(**_run_kwargs(args, trial), **extra)
    except RuntimeError as exc:
        print(f"BLOCKED: {exc}", file=sys.stderr)
        return 3
    print(json.dumps(rec, indent=2))
    return deploy_ios.record_exit_code([rec])


def _run_kwargs(args: argparse.Namespace, trial: dict | None) -> dict:
    return dict(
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
        trial=trial,
    )


def _trial_arg(
    pair_id: str | None, order: str | None, engine: str, kind: str = "cross-engine", side: str | None = None
) -> dict | None:
    """The `trial` block of a paired record. Cross-engine (default, `run-pairs`): A is Rust, B
    Unity, AB means Rust first. Same-engine (`--pair-kind same-engine --pair-side A|B`): two builds
    of one engine, e.g. Rust B1 (A) and B2 (B), compared with `compare --a rust:B1 --b rust:B2`;
    AB means A first. The default Rust-vs-Unity compare ignores same-engine pairs."""
    if not pair_id:
        return None
    order = order or "AB"
    if kind == "same-engine":
        if side not in ("A", "B"):
            raise ValueError("--pair-kind same-engine needs --pair-side A or B")
        return {"pair_id": pair_id, "order": order, "position": 1 if (order == "AB") == (side == "A") else 2, "kind": compare.SAME_ENGINE, "side": side}
    first = "rust" if order == "AB" else "unity"
    return {
        "pair_id": pair_id, "order": order, "position": 1 if engine == first else 2,
        "kind": compare.CROSS_ENGINE, "side": "A" if engine == "rust" else "B",
    }


def cmd_run_pairs(args: argparse.Namespace) -> int:
    """Paired trials in alternating AB/BA order (A = Rust, B = Unity), each pair with its own id.
    Unity runs on the app of the scene's renderer variant (suite spec unity_renderer); refused
    before any trial if that app is not built."""
    variant = unity_variants.required_variant(args.scene, args.density)
    if args.scene != "S00" and deploy_ios.discover_unity_app(shell=False, variant=variant) is None:
        print(f"BLOCKED: {args.scene} {args.density} runs on the Unity {variant} app, which is not built: `benchmark build unity-ios --renderer-variant {variant}`", file=sys.stderr)
        return 3
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    pairs = []
    records: list[dict] = []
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
            records.append(recs[engine])
        pairs.append({"pair_id": pair_id, "order": order, "rust": recs["rust"]["run_id"], "unity": recs["unity"]["run_id"]})
    print(json.dumps({"pairs": pairs}, indent=2))
    return deploy_ios.record_exit_code(records)


def current_rust_baseline() -> str | None:
    """The baseline (or candidate) id of the current Rust build summary, None without one."""
    try:
        return str(deploy_ios.load_rust_build_info()["baseline_id"])
    except (RuntimeError, OSError, json.JSONDecodeError, KeyError):
        return None


def _baseline_arg(value: str | None) -> str:
    """`--baseline` of capture-checkpoints / validate-images: as given, else the current build's.
    RuntimeError if neither names a well-formed id."""
    baseline = value or current_rust_baseline()
    if not baseline:
        raise RuntimeError("no --baseline given and no Rust build summary to take it from; build with `benchmark build rust-ios`")
    if not baselines.is_valid_record_baseline(baseline):
        raise RuntimeError(f"--baseline {baseline!r} is not a baseline id")
    return baseline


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
    summary_path = unity_summary or deploy_ios.UNITY_SUMMARY_PATH
    unity_build = image_compare.unity_build_identity(deploy_ios.unity_build_info(shell=False, summary_path=summary_path))
    if unity_build["build_id"] == image_compare.UNKNOWN:
        warnings.append("Unity build not identified (unity-build-summary.json has no app_fingerprint; rebuild Unity); this gate cannot unlock any comparison")
    return rust_build, unity_build, warnings


def gate_unity_builds(unity_summary: Path | None = None) -> tuple[dict[str, dict], list[str]]:
    """The identity of every Unity renderer variant's benchmark app the gated scenes use (suite
    spec unity_renderer), from the Unity build summary; a variant whose app is not built is
    unknown (with a warning), so its scenes' gates bind nothing."""
    spec = load_suite_spec()
    summary_path = unity_summary or deploy_ios.UNITY_SUMMARY_PATH
    needed = sorted({unity_variants.required_variant(s, str(e["density"]), spec) for s, e in spec["visual_equivalence"]["scenes"].items()})
    builds: dict[str, dict] = {}
    warnings: list[str] = []
    for variant in needed:
        ident = image_compare.unity_build_identity(deploy_ios.unity_build_info(shell=False, summary_path=summary_path, variant=variant))
        builds[variant] = ident
        # The Forward app's absence is reported by gate_build_identities.
        if ident["build_id"] == image_compare.UNKNOWN and variant != unity_variants.FORWARD:
            scenes = [s for s, e in spec["visual_equivalence"]["scenes"].items() if unity_variants.required_variant(s, str(e["density"]), spec) == variant]
            warnings.append(
                f"the Unity {variant} app is not identified (build it: `benchmark build unity-ios --renderer-variant {variant}`); "
                f"the gate of {', '.join(scenes)} cannot unlock any comparison"
            )
    return builds, warnings


def checkpoint_dir(baseline: str) -> Path:
    """Where `capture-checkpoints` writes a Rust baseline's capture (and validate-images reads it)."""
    return OUT_ROOT / "runs" / f"checkpoints-{baseline.lower()}"


def cmd_capture_checkpoints(args: argparse.Namespace) -> int:
    """Rust checkpoint screenshots of the Release app of the current build: by default the app's
    own rendered frames (`deploy_ios.capture_rust_checkpoints_in_app`), with `--method xcuitest`
    the UI tests' screenshots of the screen (`deploy_ios.capture_rust_checkpoints`, a fallback the
    gate does not compare with Unity's back buffer). `<dir>/screenshots` only if every gated
    checkpoint was captured while the app held it, and `<dir>/capture.json` either way."""
    try:
        baseline = _baseline_arg(args.baseline)
        out_dir = checkpoint_dir(baseline)
        summary = deploy_ios.load_rust_build_info()
        if summary["baseline_id"] != baseline:
            raise RuntimeError(f"the Rust build summary is for {summary['baseline_id']}, not --baseline {baseline}")
        common = {
            "destination": args.destination,
            "derived": args.derived_data or (OUT_ROOT / "builds" / "DerivedData"),
            "sdk": args.sdk,
            "gate_scenes": load_suite_spec()["visual_equivalence"]["scenes"],
        }
        if args.method == "xcuitest":
            print("WARNING: --method xcuitest takes screenshots of the whole screen (system overlays included); validate-images refuses to compare them with Unity's in-app back buffer", file=sys.stderr)
            record = deploy_ios.capture_rust_checkpoints(out_dir, **common)
        else:
            record = deploy_ios.capture_rust_checkpoints_in_app(out_dir, **common)
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({k: v for k, v in record.items() if k not in ("screenshots", "frames")} | {"screenshots": len(record["screenshots"])}, indent=2))
    if record["status"] != "PASS":
        for problem in record["problems"]:
            print(f"ERROR: {problem}", file=sys.stderr)
        print(f"ERROR: capture FAILED; no screenshots kept ({out_dir.name}/capture.json records why)", file=sys.stderr)
        return 1
    return 0


def cmd_validate_images(args: argparse.Namespace) -> int:
    spec = load_suite_spec()["visual_equivalence"]
    try:
        baseline = _baseline_arg(args.baseline)
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    rust_dir = args.rust_shots or (checkpoint_dir(baseline) / "screenshots")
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
    unity_builds, variant_warnings = gate_unity_builds()
    warnings += variant_warnings
    # Which app captured the Rust screenshots: the capture record `capture-checkpoints` wrote next
    # to them. Without one (screenshots from elsewhere, e.g. a manual `xcodebuild test`, which
    # builds a Debug app) the capture is unknown and the gate cannot unlock any comparison.
    capture_path = args.rust_capture or (rust_dir.parent / "capture.json")
    capture = deploy_ios.load_capture_record(capture_path)
    if capture is None:
        warnings.append(f"no Rust capture record ({capture_path.name}); the app that captured the Rust screenshots is unknown and this gate cannot unlock any comparison")
    elif capture.get("baseline_id") not in (None, baseline):
        print(f"ERROR: the Rust capture record is for {capture.get('baseline_id')}, not --baseline {baseline}", file=sys.stderr)
        return 2
    else:
        # A failed capture (or screenshots that are not the ones it recorded) is no evidence.
        refused = deploy_ios.capture_record_problems(capture, rust_dir)
        if refused:
            for problem in refused:
                print(f"ERROR: {problem}", file=sys.stderr)
            return 2
        if capture.get("status") is None:
            warnings.append("the Rust capture record predates checkpoint-index verification; re-capture with `benchmark capture-checkpoints`")
    rust_capture = image_compare.rust_capture_identity(capture)
    unity_capture = image_compare.unity_capture_identity()
    if capture is not None:
        # Screenshots taken in different ways are not compared: a screen capture also shows what
        # the system draws over the app, Unity's back buffer never does.
        mismatch = image_compare.capture_kind_problems(rust_capture, unity_capture)
        if mismatch:
            for problem in mismatch:
                print(f"ERROR: {problem}", file=sys.stderr)
            return 2
    for warning in warnings + image_compare.capture_binding_problems({"rust_build": rust_build, "rust_capture": rust_capture, "unity_capture": unity_capture}):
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
        rust_capture=rust_capture,
        unity_capture=unity_capture,
        unity_builds=unity_builds,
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


def current_build_fingerprints() -> dict[str, dict[str, str] | None]:
    """App fingerprints of the current builds per engine, from the build summaries (None for an
    engine whose summary is missing or records none); Unity apps keyed per renderer variant."""
    out: dict[str, dict[str, str] | None] = {"rust": None, "unity": None}
    for engine, path, key in (
        ("rust", deploy_ios.BUILD_SUMMARY_PATH, "scheme"),
        ("unity", deploy_ios.UNITY_SUMMARY_PATH, "name"),
    ):
        try:
            summary = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        # Unity: one app per renderer variant (compare.unity_build_key), not one per name, or the
        # last variant built would be "current" for every scene. Variant as deploy_ios.unity_build_info.
        apps = {
            (compare.unity_build_key(str(b[key]), unity_variants.entry_variant(b)) if engine == "unity" else str(b[key])): str(b["app_fingerprint"])
            for b in summary.get("builds") or []
            if isinstance(b, dict) and b.get(key) and b.get("app_fingerprint")
        }
        out[engine] = apps or None
    return out


def select_current_records(runs: list[dict], args: argparse.Namespace, startup: bool) -> tuple[list[dict], dict]:
    """The records of the current builds (and, for startup, with a clock source), unless
    `--include-all-records`; prints how many were excluded and why."""
    if getattr(args, "include_all_records", False):
        return runs, {"applied": False, "considered": len(runs), "kept": len(runs), "excluded": 0}
    kept, report = compare.filter_current_records(runs, current_build_fingerprints(), startup=startup)
    for engine in report["unfiltered_engines"]:
        print(f"WARNING: no {engine} build summary with app fingerprints; {engine} records not filtered by build", file=sys.stderr)
    return kept, report


def _print_exclusions(report: dict) -> None:
    if report.get("excluded"):
        print(f"Excluded {report['excluded']} of {report['considered']} records (--include-all-records keeps those of other builds):", file=sys.stderr)
        for reason, n in (report.get("excluded_by_reason") or {}).items():
            print(f"  {n} x {reason}", file=sys.stderr)


def load_all_runs(args: argparse.Namespace) -> list[dict]:
    """Every record of `runs/` and of each `--runs-root` (another checkout's or scratch runs)."""
    roots = [OUT_ROOT / "runs"] + list(getattr(args, "runs_root", None) or [])
    seen: set[str] = set()
    out: list[dict] = []
    for root in roots:
        for r in compare.load_runs(root):
            if r["run_id"] not in seen:
                seen.add(r["run_id"])
                out.append(r)
    return out


def choose_rust_baseline(requested: str, rust_runs: list[dict]) -> str:
    """`--baseline auto`: the current Rust build's baseline if it has runs here, else the baseline
    of the newest Rust run (run ids start with their UTC time); any other value as given."""
    if requested != "auto":
        return requested
    present = {str(r.get("baseline_id")) for r in rust_runs}
    current = current_rust_baseline()
    if current in present:
        return current  # type: ignore[return-value]
    newest = max(rust_runs, key=lambda r: str(r["run_id"]), default=None)
    return str(newest["baseline_id"]) if newest else (current or "unknown")


def _finish_comparison(comp: dict, out_path: Path) -> int:
    """Write the comparison, print it (JSON on stdout), then its summary with the validity first
    (stderr): numbers of a comparison that is not PASS are labelled as not a result."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(comp, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(comp, indent=2))
    for line in compare.summary_lines(comp):
        print(line, file=sys.stderr)
    if not comp["headline_valid"]:
        print(f"NOT A HEADLINE RESULT: {comp['status']}: {comp['reason']}", file=sys.stderr)
    return 0 if comp["status"] in {"PASS", "PROVISIONAL"} else (3 if comp["status"] == "BLOCKED" else 1)


def _same_engine_excluded(runs: list[dict], all_runs: list[dict], report: dict) -> list[dict]:
    """The default Rust-vs-Unity comparison ignores same-engine pair records (counted)."""
    kinds = compare.pair_kinds(all_runs)
    kept, _ = compare.exclude_pair_kind(
        runs, kinds, compare.SAME_ENGINE, "same-engine pair record (engine vs engine: compare --a ENGINE:ID --b ENGINE:ID)", report
    )
    return kept


def cmd_compare_startup(args: argparse.Namespace) -> int:
    """Startup records (`benchmark startup`) of both engines for one scene, refused unless both
    were measured with the same clock (compare.compare_startup_runs)."""
    runs = [
        r
        for r in load_all_runs(args)
        if r["status"] != "INVALID"
        and r.get("measurement_method") == "app_startup"
        and r["scenario"] == args.scene
        and (args.density is None or r["scene_density"] == args.density)
    ]
    runs, record_filter = select_current_records(runs, args, startup=True)
    _print_exclusions(record_filter)
    rust_candidates = [r for r in runs if r["engine"] == "rust"]
    chosen_baseline = choose_rust_baseline(args.baseline, rust_candidates)
    rust_runs = [r for r in rust_candidates if r.get("baseline_id") == chosen_baseline]
    unity_runs = [r for r in runs if r["engine"] == "unity" and r.get("baseline_id") == baselines.UNITY_BASELINE]
    gate_spec = load_suite_spec()["visual_equivalence"]
    eq_file = OUT_ROOT / "comparisons" / image_compare.equivalence_file_name(chosen_baseline)
    gate = image_compare.load_visual_gate(eq_file, args.scene, args.density, chosen_baseline, gate_spec)
    comp = compare.compare_startup_runs(rust_runs, unity_runs, visual_gate=gate)
    comp["rust_baseline"] = chosen_baseline
    comp["record_filter"] = record_filter
    suffix = f"-{args.density}" if args.density else ""
    return _finish_comparison(comp, OUT_ROOT / "comparisons" / f"compare-startup-{args.scene}{suffix}.json")


NON_RENDER_METHODS = {"app_startup", "app_idle", "app_checkpoints"}


def _render_runs(runs: list[dict], args: argparse.Namespace) -> list[dict]:
    """Continuous-rendering records of the scene, density, target FPS (and --method)."""
    return [
        r
        for r in runs
        if r["scenario"] == args.scene
        and (args.density is None or r["scene_density"] == args.density)
        and r.get("render_settings", {}).get("render_mode", "continuous") == "continuous"
        and r.get("measurement_method") not in NON_RENDER_METHODS
        and int(r.get("render_settings", {}).get("target_fps", 60)) == args.target_fps
        and (not args.method or r.get("measurement_method") == args.method)
    ]


def _engine_suffix(args: argparse.Namespace) -> str:
    suffix = f"-{args.density}" if args.density else ""
    return suffix + ("" if args.target_fps == 60 else f"-{args.target_fps}fps")


def cmd_compare_engines(args: argparse.Namespace) -> int:
    """`compare --a ENGINE:ID --b ENGINE:ID`: two builds of one engine, paired by `trial.pair_id`
    (same-engine pairs, `run --pair-kind same-engine`). Each side keeps the records of its newest
    build; cross-engine pair records are not part of it (both counted in `record_filter`)."""
    try:
        a_engine, a_id = compare.parse_engine_spec(args.a)
        b_engine, b_id = compare.parse_engine_spec(args.b)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    all_runs = [r for r in load_all_runs(args) if r["status"] != "INVALID"]
    runs = [r for r in _render_runs(all_runs, args) if (r["engine"], r.get("baseline_id")) in {(a_engine, a_id), (b_engine, b_id)}]
    record_filter: dict = {"applied": True, "mode": "engine_vs_engine", "considered": len(runs), "kept": len(runs), "excluded": 0, "excluded_by_reason": {}, "excluded_runs": []}
    runs, _ = compare.exclude_pair_kind(
        runs, compare.pair_kinds(all_runs), compare.CROSS_ENGINE, "cross-engine pair record (Rust vs Unity: the default compare)", record_filter
    )
    a_runs = [r for r in runs if (r["engine"], r.get("baseline_id")) == (a_engine, a_id)]
    b_runs = [r for r in runs if (r["engine"], r.get("baseline_id")) == (b_engine, b_id)]
    if not args.include_all_records:
        a_runs = compare.newest_build_only(a_runs, args.a, record_filter)
        b_runs = compare.newest_build_only(b_runs, args.b, record_filter)
    _print_exclusions(record_filter)
    comp = compare.compare_engine_runs(a_runs, b_runs, args.a, args.b)
    comp["record_filter"] = record_filter
    comp["target_fps"] = args.target_fps
    name = f"compare-{a_engine}-{a_id}-vs-{b_engine}-{b_id}-{args.scene}{_engine_suffix(args)}.json"
    return _finish_comparison(comp, OUT_ROOT / "comparisons" / name)


def cmd_compare(args: argparse.Namespace) -> int:
    if bool(args.a) != bool(args.b):
        print("ERROR: engine-vs-engine compare needs both --a and --b (e.g. --a rust:B1 --b rust:B2)", file=sys.stderr)
        return 2
    if args.a:
        if args.kind != "render":
            print("ERROR: --a/--b compare rendering trials only", file=sys.stderr)
            return 2
        return cmd_compare_engines(args)
    if args.kind == "startup":
        return cmd_compare_startup(args)
    all_runs = [r for r in load_all_runs(args) if r["status"] != "INVALID"]
    candidates = _render_runs(all_runs, args)
    rust_candidates = [r for r in candidates if r["engine"] == "rust"]
    chosen_baseline = choose_rust_baseline(args.baseline, rust_candidates)
    rust_runs = [r for r in rust_candidates if r.get("baseline_id") == chosen_baseline]
    unity_runs = [r for r in candidates if r["engine"] == "unity" and r.get("baseline_id") == baselines.UNITY_BASELINE]
    kept, record_filter = select_current_records(rust_runs + unity_runs, args, startup=False)
    # Same-engine pairs (e.g. Rust B1 vs B2) have no Unity side by design: not pairing problems.
    kept = _same_engine_excluded(kept, all_runs, record_filter)
    _print_exclusions(record_filter)
    rust_runs = [r for r in kept if r["engine"] == "rust"]
    unity_runs = [r for r in kept if r["engine"] == "unity"]
    gate_spec = load_suite_spec()["visual_equivalence"]
    eq_file = OUT_ROOT / "comparisons" / image_compare.equivalence_file_name(chosen_baseline)
    gate = image_compare.load_visual_gate(eq_file, args.scene, args.density, chosen_baseline, gate_spec)
    comp = compare.compare_paired_runs(rust_runs, unity_runs, visual_gate=gate)
    comp["rust_baseline"] = chosen_baseline
    comp["record_filter"] = record_filter
    comp["target_fps"] = args.target_fps
    return _finish_comparison(comp, OUT_ROOT / "comparisons" / f"compare-{args.scene}{_engine_suffix(args)}.json")


def cmd_register_baseline(args: argparse.Namespace) -> int:
    """Register a committed SHA as a Rust baseline id: locally (gitignored, the default) or, with
    `--official`, in the tracked suite spec."""
    try:
        entry = baselines.register_baseline(args.id, args.sha, args.description, official=args.official, repo=REPO_ROOT, spec_path=SUITE_SPEC)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    where = "shared/manifests/suite-spec.json (tracked: commit it)" if entry["source"] == "suite-spec" else "the local registry (gitignored)"
    print(json.dumps(entry, indent=2))
    print(f"Registered {entry['id']} = {entry['sha']} in {where}. Build it with `benchmark build rust-ios` at that commit.", file=sys.stderr)
    return 0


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
    print(
        json.dumps(
            {"trials": len(results), "runs": [{"run_id": r["run_id"], "status": r["status"]} for r in results]},
            indent=2,
        )
    )
    # Non-zero if any trial did not produce a PASS/PROVISIONAL record (a failed launch included).
    return deploy_ios.record_exit_code(results)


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
    if args.metal_trace:
        # Both engines: the trace's GPU work per idle window goes into the record
        # (`idle_trace_*`, deploy_ios.idle_trace_metrics).
        kwargs["with_metal_trace"] = True
    rec = fn(**kwargs)  # type: ignore[arg-type]
    print(json.dumps(rec, indent=2))
    return deploy_ios.record_exit_code([rec])


def cmd_energy(args: argparse.Namespace) -> int:
    manifest = getattr(args, "import_power_profiler", None)
    if manifest is not None:
        try:
            evidence = energy.import_power_profiler(manifest, allow_synthetic=args.allow_synthetic)
        except energy.EvidenceError as error:
            print(json.dumps({"status": "INVALID", "reason": str(error)}, indent=2))
            return 2
        print(json.dumps(evidence, indent=2, sort_keys=True, allow_nan=False))
        return 0 if evidence["status"] in {"IMPORTED", "SYNTHETIC"} else 3
    if getattr(args, "allow_synthetic", False):
        print(json.dumps({"status": "INVALID", "reason": "--allow-synthetic requires --import-power-profiler"}, indent=2))
        return 2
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
    bd.add_argument(
        "--renderer-variant",
        choices=unity_variants.variants(),
        default=unity_variants.FORWARD,
        help="Unity: which renderer's benchmark app to build (suite spec unity_renderer); forward_plus builds the Forward+ app beside the Forward one",
    )
    bd.add_argument(
        "--allow-provisioning-updates",
        action="store_true",
        help="Pass -allowProvisioningUpdates to xcodebuild (both targets; as capture-checkpoints --method xcuitest needs for the UI-test runner)",
    )
    bd.add_argument("--allow-any-unity-version", action="store_true")
    bd.add_argument("--prepare-only", action="store_true")
    bd.add_argument("--skip-unity-export", action="store_true")
    bd.add_argument("--profile", default=None, help="Cargo profile for build-xcframework.sh (default: its --release profile)")
    label = bd.add_mutually_exclusive_group()
    label.add_argument(
        "--baseline-id",
        default=None,
        help="Label a HEAD that is not the registered commit (any registered id, see register-baseline); accepted only if its engine inputs are identical to that commit's",
    )
    label.add_argument(
        "--candidate",
        default=None,
        metavar="LABEL",
        help="Build an engine that is not a registered baseline (e.g. an uncommitted change) as candidate-LABEL: its base SHA and engine-diff hash are recorded and every comparison is PROVISIONAL",
    )
    bd.set_defaults(func=cmd_build)

    rb = sub.add_parser("register-baseline", help="Register a committed SHA as a Rust baseline id (local registry; --official: the tracked suite spec)")
    rb.add_argument("--id", required=True, help="Baseline id, e.g. B2 (capital letter first)")
    rb.add_argument("--sha", required=True, help="A commit of this clone (full or abbreviated SHA, or a revision such as HEAD)")
    rb.add_argument("--description", required=True, help="What this commit is")
    rb.add_argument("--official", action="store_true", help="Write shared/manifests/suite-spec.json (tracked) instead of the gitignored local registry")
    rb.set_defaults(func=cmd_register_baseline)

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
    rn.add_argument("--pair-id", default=None, help="Trial pair id shared with the other run of the pair (see run-pairs)")
    rn.add_argument("--pair-order", choices=["AB", "BA"], default=None, help="Order of the pair: AB = A first (cross-engine: A is Rust)")
    rn.add_argument(
        "--pair-kind",
        choices=["cross-engine", "same-engine"],
        default="cross-engine",
        help="cross-engine: a Rust/Unity pair (default); same-engine: two builds of one engine, compared with compare --a/--b",
    )
    rn.add_argument("--pair-side", choices=["A", "B"], default=None, help="With --pair-kind same-engine: which side of the pair this build is")
    rn.add_argument(
        "--unity-renderer-variant",
        choices=unity_variants.variants(),
        default=None,
        help="Unity: run this renderer's app instead of the scene's (suite spec unity_renderer); compare refuses such a run",
    )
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

    cc = sub.add_parser(
        "capture-checkpoints",
        help="Rust checkpoint screenshots: the UI tests run against the Release app of the current build",
    )
    cc.add_argument("--baseline", default=None, help="Baseline or candidate id of the build (default: the current Rust build summary's)")
    cc.add_argument(
        "--method",
        choices=["in-app", "xcuitest"],
        default="in-app",
        help="in-app: the app reads back the frame it rendered (default, like Unity's back buffer); xcuitest: UI-test screenshots of the screen (fallback; not comparable with Unity)",
    )
    cc.add_argument("--destination", default=None, help="Destination with an id, e.g. 'platform=iOS,id=<UDID>' (default: the paired device)")
    cc.add_argument("--derived-data", type=Path, default=None, help="DerivedData of the build (default: the suite's)")
    cc.add_argument("--sdk", choices=["iphoneos", "iphonesimulator"], default="iphoneos", help="iphonesimulator: smoke test only")
    cc.set_defaults(func=cmd_capture_checkpoints)

    vi = sub.add_parser("validate-images", help="Cross-engine visual-equivalence gate from checkpoint screenshots")
    vi.add_argument("--baseline", default=None, help="Baseline or candidate id of the Rust build (default: the current Rust build summary's)")
    vi.add_argument("--rust-shots", type=Path, default=None, help="Rust checkpoint PNGs (default: runs/checkpoints-<baseline>/screenshots)")
    vi.add_argument("--unity-shots", type=Path, default=None, help="Unity checkpoint PNGs (default: runs/checkpoints-u0/screenshots)")
    vi.add_argument("--rust-xcresult", type=Path, default=None, help="Export the Rust PNGs from this CheckpointCaptureUITests result bundle first")
    vi.add_argument(
        "--rust-capture",
        type=Path,
        default=None,
        help="Capture record of the Rust screenshots (default: capture.json next to the screenshots directory)",
    )
    vi.set_defaults(func=cmd_validate_images)

    cp = sub.add_parser("compare")
    cp.add_argument("--scene", required=True)
    cp.add_argument("--density", default=None)
    cp.add_argument("--target-fps", type=int, choices=[60, 120], default=60)
    cp.add_argument("--baseline", default="auto", help="Rust baseline or candidate id (default auto: the current Rust build's, else the newest run's)")
    cp.add_argument("--a", default=None, metavar="ENGINE:ID", help="Engine vs engine: side A, e.g. rust:B1 (needs --b)")
    cp.add_argument("--b", default=None, metavar="ENGINE:ID", help="Engine vs engine: side B, e.g. rust:B2 or rust:candidate-fix")
    cp.add_argument("--runs-root", type=Path, action="append", default=None, help="Also read the records of this runs/ directory (repeatable), e.g. another checkout's")
    cp.add_argument("--method", default=None, help="Only runs of this measurement_method (e.g. xctrace_metal_system_trace)")
    cp.add_argument(
        "--kind",
        choices=["render", "startup"],
        default="render",
        help="render: paired rendering trials (default); startup: `benchmark startup` records, refused unless both engines used the same startup clock",
    )
    cp.add_argument(
        "--include-all-records",
        action="store_true",
        help="Compare every record in runs/, not only those of the current builds (and, for startup, with a clock source; with --a/--b, not only each side's newest build)",
    )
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

    en = sub.add_parser("energy")
    en.add_argument("--import-power-profiler", type=Path, metavar="MANIFEST",
                    help="validate manually exported Power Profiler evidence and print JSON offline")
    en.add_argument("--allow-synthetic", action="store_true",
                    help="allow explicitly marked fixture evidence for the offline import")
    en.set_defaults(func=cmd_energy)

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
