"""Baseline registry and candidates, comparison numbers of invalid comparisons, engine-vs-engine
pairing, in-app checkpoint capture, and Unity renderer variants (stdlib unittest)."""

from __future__ import annotations

import copy
import hashlib
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

BENCH_ROOT = Path(__file__).resolve().parents[1]
for sub in ("analysis", "build", "deploy", "capture", "reporting", "environment"):
    sys.path.insert(0, str(BENCH_ROOT / "scripts" / sub))
sys.path.insert(0, str(BENCH_ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import baselines  # noqa: E402
import build_rust_ios  # noqa: E402
import build_unity_ios  # noqa: E402
import cli  # noqa: E402
import compare  # noqa: E402
import deploy_ios  # noqa: E402
import generate_report  # noqa: E402
import image_compare  # noqa: E402
import unity_variants  # noqa: E402
from test_build_binding import _bound_gate, _pair, _summary  # noqa: E402
from test_gates_and_provenance import _write_shots  # noqa: E402
from test_stats_and_schema import SYNTHETIC_RUST_CAPTURE, _synthetic_run  # noqa: E402

SHA_X = "1" * 40
SHA_Y = "2" * 40
SPEC = json.loads((BENCH_ROOT / "shared" / "manifests" / "suite-spec.json").read_text(encoding="utf-8"))


def _spec_file(tmp: Path, baselines_value: dict | None = None) -> Path:
    spec = {"rust_baselines": baselines_value if baselines_value is not None else {"B0": {"sha": SHA_X, "description": "old"}}}
    path = tmp / "suite-spec.json"
    path.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    return path


def _resolver(known: dict[str, str]):
    return lambda rev: known.get(rev)


class TestBaselineRegistry(unittest.TestCase):
    def test_ids_and_candidates(self) -> None:
        for good in ("B0", "B1", "B2", "B2-lightloop", "candidate-fix", "candidate-s07.2"):
            self.assertTrue(baselines.is_valid_record_baseline(good), good)
        for bad in ("b2", "", "candidate-", "candidate-Fix", "B 2", None, "x" * 40):
            self.assertFalse(baselines.is_valid_record_baseline(bad), bad)
        self.assertEqual(baselines.candidate_id("fix"), "candidate-fix")
        with self.assertRaises(ValueError):
            baselines.candidate_id("Not Valid")

    def test_no_hard_coded_baseline_ids_left(self) -> None:
        # Only the registry (suite spec / local file) names Rust baselines.
        for path in [*(BENCH_ROOT / "scripts").rglob("*.py"), *(BENCH_ROOT / "shared" / "schemas").glob("*.json")]:
            text = path.read_text(encoding="utf-8")
            self.assertNotRegex(text, r'choices=\[[^\]]*"B[01]"', str(path))
            self.assertNotRegex(text, r'"enum": \[\s*"B0"', str(path))
            self.assertNotIn('== "B1"', text, str(path))

    def test_registry_reads_both_forms_and_the_local_file(self) -> None:
        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t)
            spec = _spec_file(tmp, {"B0": SHA_X, "B1": {"sha": SHA_Y, "description": "main"}})
            reg = baselines.load_registry(spec)
            self.assertEqual({k: (v["sha"], v["source"]) for k, v in reg.items()}, {"B0": (SHA_X, "suite-spec"), "B1": (SHA_Y, "suite-spec")})
            # The local registry sits next to the spec (gitignored *.local.json) and adds ids.
            entry = baselines.register_baseline("B2", "HEAD", "the fix", spec_path=spec, resolver=_resolver({"HEAD": "3" * 40}))
            self.assertEqual((entry["source"], entry["sha"]), ("local", "3" * 40))
            self.assertTrue(baselines.local_registry_path(spec).name.endswith(".local.json"))
            self.assertEqual(baselines.registered_baselines(spec)["B2"], "3" * 40)
            self.assertEqual(baselines.baseline_source("B2", spec), "local")
            self.assertEqual(baselines.baseline_source("candidate-x", spec), "candidate")
            self.assertEqual(baselines.baseline_source("B9", spec), "unregistered")
            # The tracked spec is untouched by a local registration.
            self.assertNotIn("B2", json.loads(spec.read_text())["rust_baselines"])

    def test_register_refusals(self) -> None:
        with tempfile.TemporaryDirectory() as t:
            spec = _spec_file(Path(t))
            res = _resolver({"HEAD": SHA_Y, "old": SHA_X})
            for bad_id in ("U0", "SYNTHETIC", "candidate-x", "b2"):
                with self.assertRaises(ValueError):
                    baselines.register_baseline(bad_id, "HEAD", "d", spec_path=spec, resolver=res)
            with self.assertRaisesRegex(ValueError, "description"):
                baselines.register_baseline("B2", "HEAD", "  ", spec_path=spec, resolver=res)
            with self.assertRaisesRegex(ValueError, "committed SHA"):
                baselines.register_baseline("B2", "nope", "d", spec_path=spec, resolver=res)
            with self.assertRaisesRegex(ValueError, "already registered as B0"):
                baselines.register_baseline("B2", "old", "d", spec_path=spec, resolver=res)
            with self.assertRaisesRegex(ValueError, "official"):
                baselines.register_baseline("B0", "old", "d", spec_path=spec, resolver=res)
            with self.assertRaisesRegex(ValueError, "pick a new id"):
                baselines.register_baseline("B0", "HEAD", "d", official=True, spec_path=spec, resolver=res)
            # --official writes the tracked spec and drops a local entry of that id.
            baselines.register_baseline("B2", "HEAD", "local first", spec_path=spec, resolver=res)
            entry = baselines.register_baseline("B2", "HEAD", "now official", official=True, spec_path=spec, resolver=res)
            self.assertEqual(entry["source"], "suite-spec")
            self.assertEqual(json.loads(spec.read_text())["rust_baselines"]["B2"], {"sha": SHA_Y, "description": "now official"})
            self.assertEqual(baselines.baseline_source("B2", spec), "suite-spec")

    def test_register_baseline_cli_uses_a_real_commit(self) -> None:
        with tempfile.TemporaryDirectory() as t:
            spec = _spec_file(Path(t))
            head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=BENCH_ROOT, capture_output=True, text=True, check=True).stdout.strip()
            with mock.patch.object(cli, "SUITE_SPEC", spec), mock.patch("builtins.print"):
                self.assertEqual(cli.main(["register-baseline", "--id", "B7", "--sha", "HEAD", "--description", "test"]), 0)
                self.assertEqual(cli.main(["register-baseline", "--id", "B8", "--sha", "0" * 40, "--description", "absent"]), 2)
            self.assertEqual(baselines.registered_baselines(spec)["B7"], head)

    def test_build_refuses_a_dirty_engine_and_offers_a_candidate(self) -> None:
        with tempfile.TemporaryDirectory() as t:
            spec = _spec_file(Path(t))
            with self.assertRaisesRegex(RuntimeError, "--candidate"):
                build_rust_ios.resolve_build_baseline(SHA_X, None, spec, changes=lambda *a: [], engine_dirty=True, dirty_paths=["crates/x.rs"])
            git = {"sha": SHA_X, "engine_dirty": True, "engine_dirty_paths": ["crates/x.rs"]}
            rec = build_rust_ios.candidate_record("light-fix", git, spec, changes=lambda *a: [], diff_hash=lambda: "a" * 64)
            self.assertEqual((rec["baseline_id"], rec["baseline_source"], rec["baseline_registered"]), ("candidate-light-fix", "candidate", False))
            self.assertEqual(rec["candidate"]["base_sha"], SHA_X)
            self.assertEqual(rec["candidate"]["base_baseline"], "B0")  # HEAD has B0's engine inputs
            self.assertEqual(rec["candidate"]["engine_diff_sha256"], "a" * 64)
            self.assertIn("never a headline", rec["candidate_reason"])
            with self.assertRaises(RuntimeError):
                build_rust_ios.candidate_record("Bad Label", git, spec, changes=lambda *a: [], diff_hash=lambda: "a" * 64)

    def test_candidate_runs_are_capped_at_provisional(self) -> None:
        summary = _summary(baseline="candidate-fix", dirty=True)
        summary["candidate"] = {"label": "fix", "base_sha": SHA_X, "engine_diff_sha256": "b" * 64}
        info = deploy_ios.rust_build_info(summary)
        self.assertEqual(info["candidate"]["engine_diff_sha256"], "b" * 64)
        self.assertIn("-candidate-bbbbbbbbbbbb", deploy_ios.rust_engine_version(summary))
        r, u = _pair()
        for run in r:
            run["baseline_id"] = "candidate-fix"
            run["build"] = info
        comp = compare.compare_paired_runs(r, u, visual_gate=_bound_gate(r[0], u[0]))
        self.assertEqual(comp["status"], "PROVISIONAL")
        self.assertFalse(comp["headline_valid"])
        self.assertTrue(any("candidate build" in why for why in comp["provisional_reasons"]))

    def test_build_cli_passes_candidate_and_provisioning_flags(self) -> None:
        args = cli.build_parser().parse_args(["build", "rust-ios", "--candidate", "fix", "--allow-provisioning-updates"])
        with mock.patch.object(build_rust_ios, "main", return_value=0) as main:
            self.assertEqual(cli.cmd_build(args), 0)
        self.assertIn("--candidate", sys.argv)
        self.assertIn("--allow-provisioning-updates", sys.argv)
        main.assert_called_once()
        with self.assertRaises(SystemExit):
            with mock.patch("sys.stderr"):
                cli.build_parser().parse_args(["build", "rust-ios", "--candidate", "fix", "--baseline-id", "B1"])
        args = cli.build_parser().parse_args(["build", "unity-ios", "--renderer-variant", "forward_plus", "--allow-provisioning-updates"])
        with mock.patch.object(build_unity_ios, "main", return_value=0):
            cli.cmd_build(args)
        self.assertEqual(sys.argv[:3], ["build_unity_ios.py", "--renderer-variant", "forward_plus"])
        self.assertIn("--allow-provisioning-updates", sys.argv)


class TestInvalidComparisonsShowNumbers(unittest.TestCase):
    def test_failed_gate_still_computes_labelled_numbers(self) -> None:
        r, u = _pair(3)
        for i, (a, b) in enumerate(zip(r, u)):
            a["metrics"]["gpu_busy_per_frame_ms"] = 2.0 + i * 0.01
            b["metrics"]["gpu_busy_per_frame_ms"] = 4.0 + i * 0.01
        gate = {"status": "FAIL", "reason": "S02 0/4 pass"}
        comp = compare.compare_paired_runs(r, u, visual_gate=gate)
        self.assertEqual(comp["status"], "INVALID")
        self.assertFalse(comp["headline_valid"])
        self.assertTrue(comp["invalid_reasons"][0].startswith("Visual-equivalence gate FAIL"))
        self.assertIn("NOT A HEADLINE RESULT", comp["numbers"])
        gpu = comp["metrics"]["gpu_busy_per_frame_ms"]
        self.assertAlmostEqual(gpu["improvement"], 0.5, places=2)
        lines = compare.summary_lines(comp)
        self.assertTrue(lines[0].startswith("=== INVALID: NOT A HEADLINE RESULT"))
        self.assertTrue(any("not a result" in line for line in lines))

    def test_partial_metric_uses_the_pairs_that_have_it(self) -> None:
        r, u = _pair(2)
        r[0]["metrics"].pop("gpu_busy_per_frame_ms", None)
        comp = compare.compare_paired_runs(r, u, visual_gate=_bound_gate(r[0], u[0]))
        gpu = comp["metrics"]["gpu_busy_per_frame_ms"]
        self.assertEqual((gpu["status"], gpu["n_pairs"], gpu["pairs_missing_metric"]), ("PARTIAL", 1, 1))

    def test_startup_compare_also_shows_numbers(self) -> None:
        def rec(rid: str, engine: str, ms: float, source: str) -> dict:
            out = _synthetic_run(rid, engine)
            out.update(scenario="S02", scene_density="default", measurement_method="app_startup")
            out["metrics"] = {"startup_first_presented_ms": ms}
            out["startup_clock"] = {"source": source}
            return out

        comp = compare.compare_startup_runs([rec("r", "rust", 500.0, "a")], [rec("u", "unity", 250.0, "b")], visual_gate=None)
        self.assertEqual(comp["status"], "INVALID")
        self.assertEqual(comp["metrics"]["startup_first_presented_ms"]["rust_median"], 500.0)


def _same_engine_runs(n: int = 3, b_factor: float = 0.8) -> tuple[list[dict], list[dict]]:
    a_runs, b_runs = [], []
    for i in range(n):
        for side, bid, runs, factor in (("A", "B1", a_runs, 1.0), ("B", "B2", b_runs, b_factor)):
            rec = _synthetic_run(f"20260101T00000{i}Z-{side}", "rust", pair_id=f"e{i}")
            rec["baseline_id"] = bid
            rec["engine_version"] = f"0.1.0-{bid}"
            rec["trial"].update(kind="same_engine", side=side)
            rec["metrics"]["gpu_busy_per_frame_ms"] = (2.5 + 0.01 * i) * factor
            runs.append(rec)
    return a_runs, b_runs


class TestEngineVsEngine(unittest.TestCase):
    def test_pair_kinds_stated_or_inferred(self) -> None:
        a, b = _same_engine_runs(1)
        r, u = _pair(1)
        legacy = [copy.deepcopy(a[0]), copy.deepcopy(b[0])]
        for run in legacy:
            run["trial"] = {"pair_id": "old", "order": "AB", "position": 1}
        lone = _synthetic_run("lone", "rust", pair_id="lone")
        kinds = compare.pair_kinds(a + b + r + u + legacy + [lone])
        self.assertEqual(kinds["e0"], compare.SAME_ENGINE)
        self.assertEqual(kinds["p0"], compare.CROSS_ENGINE)
        self.assertEqual(kinds["old"], compare.SAME_ENGINE)  # two Rust records, no Unity
        self.assertEqual(kinds["lone"], compare.UNKNOWN_KIND)

    def test_engine_compare_pairs_by_pair_id(self) -> None:
        a, b = _same_engine_runs(3)
        comp = compare.compare_engine_runs(a, list(reversed(b)), "rust:B1", "rust:B2")
        self.assertEqual((comp["status"], comp["n_pairs"], comp["kind"]), ("PASS", 3, "engine_vs_engine"))
        self.assertEqual(comp["visual_gate"]["status"], "NOT_APPLICABLE")
        gpu = comp["metrics"]["gpu_busy_per_frame_ms"]
        self.assertAlmostEqual(gpu["improvement"], 0.2, places=3)  # B 20% less GPU time than A
        self.assertAlmostEqual(gpu["b_relative_change"], -0.2, places=3)
        self.assertEqual(comp["a_run_ids"], [r["run_id"] for r in a])

    def test_engine_compare_refusals_and_caps(self) -> None:
        a, b = _same_engine_runs(3)
        self.assertEqual(compare.compare_engine_runs(a, b, "rust:B1", "unity:U0")["status"], "INVALID")
        self.assertEqual(compare.compare_engine_runs(a, a, "rust:B1", "rust:B1")["status"], "INVALID")
        with self.assertRaises(ValueError):
            compare.parse_engine_spec("B1")
        # A failed run leaves its pair out: PROVISIONAL, named.
        failed = copy.deepcopy(a)
        failed[1]["status"] = "FAIL"
        comp = compare.compare_engine_runs(failed, b, "rust:B1", "rust:B2")
        self.assertEqual((comp["status"], comp["n_pairs"]), ("PROVISIONAL", 2))
        self.assertTrue(any(failed[1]["run_id"] in why for why in comp["provisional_reasons"]))
        self.assertTrue(comp["metrics"])
        # A candidate side caps it at PROVISIONAL.
        cand = copy.deepcopy(b)
        for run in cand:
            run["baseline_id"] = "candidate-fix"
        comp = compare.compare_engine_runs(a, cand, "rust:B1", "rust:candidate-fix")
        self.assertEqual(comp["status"], "PROVISIONAL")
        # Another device on one side makes it INVALID, numbers still there.
        other = copy.deepcopy(b)
        for run in other:
            run["device"] = {**run.get("device", {}), "product_type": "iPhone99,9"}
        comp = compare.compare_engine_runs(a, other, "rust:B1", "rust:B2")
        self.assertEqual(comp["status"], "INVALID")
        self.assertTrue(comp["metrics"]["gpu_busy_per_frame_ms"]["improvement"])

    def test_default_compare_ignores_same_engine_records(self) -> None:
        a, b = _same_engine_runs(3)
        r, u = _pair(1, scene="S09", density="1x")
        for run in a + b:
            run["scenario"], run["scene_density"] = "S09", "1x"
        r[0]["baseline_id"], u[0]["baseline_id"] = "B1", "U0"  # SYNTHETIC records are not loaded
        b_all = a + b + r + u
        with tempfile.TemporaryDirectory() as t:
            out = Path(t)
            for run in b_all:
                d = out / "runs" / run["run_id"]
                d.mkdir(parents=True)
                (d / "measurements.json").write_text(json.dumps(run), encoding="utf-8")
            gate = _bound_gate(r[0], u[0])
            with mock.patch.object(cli, "OUT_ROOT", out), mock.patch.object(cli.image_compare, "load_visual_gate", return_value=gate), mock.patch.object(
                cli, "current_build_fingerprints", return_value={"rust": None, "unity": None}
            ), mock.patch("builtins.print"):
                code = cli.main(["compare", "--scene", "S09", "--density", "1x", "--baseline", "B1"])
                doc = json.loads((out / "comparisons" / "compare-S09-1x.json").read_text())
                self.assertEqual(doc.get("pairing_problems"), [], doc["reason"])
                self.assertEqual(doc["record_filter"]["excluded"], 3)  # the B1 halves of the same-engine pairs
                self.assertEqual(code, 0, doc["reason"])
                # Engine vs engine reads the same runs/ and writes its own file.
                self.assertEqual(cli.main(["compare", "--scene", "S09", "--density", "1x", "--a", "rust:B1", "--b", "rust:B2"]), 0)
                eve = json.loads((out / "comparisons" / "compare-rust-B1-vs-rust-B2-S09-1x.json").read_text())
                self.assertEqual((eve["status"], eve["n_pairs"]), ("PASS", 3))
                self.assertEqual(eve["record_filter"]["excluded"], 1)  # the cross-engine Rust record
                rep = generate_report.generate_report(out_root=out)
                self.assertEqual(rep["engine_vs_engine_comparisons"][0]["status"], "PASS")
                self.assertIn("1b. Engine vs Engine", (out / "reports" / "phase0-report.md").read_text())

    def test_same_engine_trial_block(self) -> None:
        self.assertEqual(
            cli._trial_arg("x", "BA", "rust", "same-engine", "B"),
            {"pair_id": "x", "order": "BA", "position": 1, "kind": "same_engine", "side": "B"},
        )
        with self.assertRaises(ValueError):
            cli._trial_arg("x", "AB", "rust", "same-engine", None)


def _png(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image_compare.encode_png_rgba(path, 4, 4, bytes([*color, 255]) * 16)


class _FakeSimulator:
    """simctl as the in-app capture uses it: install, container lookup, launch (writes what the
    app would), terminate."""

    def __init__(self, root: Path, tamper: bool = False, skip: int | None = None) -> None:
        self.container = root / "container"
        self.installed: set[str] = set()
        self.tamper = tamper
        self.skip = skip
        self.launches: list[list[str]] = []

    def run(self, cmd: list[str], **_: Any) -> subprocess.CompletedProcess:
        if cmd[:3] == ["xcrun", "simctl", "install"]:
            self.installed.add(deploy_ios.RUST_BUNDLE_ID)
            return subprocess.CompletedProcess(cmd, 0, "", "")
        if cmd[:3] == ["xcrun", "simctl", "get_app_container"]:
            if cmd[-1] == "data":
                return subprocess.CompletedProcess(cmd, 0, str(self.container) + "\n", "")
            return subprocess.CompletedProcess(cmd, 0 if cmd[-1] in self.installed else 1, "", "")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    def launch(self, cmd: list[str], timeout: float) -> tuple[str, int | None]:
        self.launches.append(cmd)
        args = cmd[cmd.index(deploy_ios.RUST_BUNDLE_ID) + 1 :]
        opt = {args[i]: args[i + 1] for i in range(0, len(args) - 1) if args[i].startswith("--") and not args[i + 1].startswith("--")}
        self.assert_capture_flags(args)
        scene, density, run_id = opt["--scene"], opt["--density"], opt["--run-id"]
        count = SCENES[scene]["checkpoints"]
        run_dir = self.container / "Documents" / "bench-runs" / run_id
        shots = []
        for n in range(1, count + 1):
            if n == self.skip:
                continue
            name = f"{scene}_{density}_CP{n:02d}.png"
            _png(run_dir / "screenshots" / name, (10 * n, 20, 30))
            sha = hashlib.sha256((run_dir / "screenshots" / name).read_bytes()).hexdigest()
            shots.append({"file": name, "checkpoint": n, "expected": n, "reported_before": n, "reported_after": n, "frame_index": 10 + n, "width": 4, "height": 4, "sha256": sha})
        if self.tamper:
            _png(run_dir / "screenshots" / f"{scene}_{density}_CP01.png", (1, 2, 3))
        payload = {
            "status": "PASS",
            "errors": [],
            "metrics": {"checkpoint_capture": {"method": "in-app-drawable-readback", "method_kind": "in_app_back_buffer", "pixel_format": "bgra8Unorm_srgb", "shots": shots}},
        }
        (run_dir / "measurements.json").write_text(json.dumps(payload), encoding="utf-8")
        return "W3D-PHASE0-DONE " + json.dumps(payload) + "\n", None

    @staticmethod
    def assert_capture_flags(args: list[str]) -> None:
        assert "--capture-frames" in args and args[args.index("--mode") + 1] == "checkpoints", args


SCENES = {"S02": {"density": "default", "checkpoints": 2}, "S07": {"density": "16", "checkpoints": 1}}


class TestInAppCapture(unittest.TestCase):
    def _fixture(self, tmp: Path) -> tuple[Path, Path]:
        derived = tmp / "dd"
        app = derived / "Build" / "Products" / "Release-iphonesimulator" / "WGPU3DBench.app"
        app.mkdir(parents=True)
        (app / "WGPU3DBench").write_bytes(b"bench")
        summary = _summary()
        summary["builds"][1]["app_fingerprint"] = build_rust_ios.app_fingerprint(app)
        path = tmp / "summary.json"
        path.write_text(json.dumps(summary), encoding="utf-8")
        return derived, path

    def _capture(self, tmp: Path, sim: _FakeSimulator, derived: Path, summary: Path) -> dict:
        return deploy_ios.capture_rust_checkpoints_in_app(
            tmp / "cap",
            destination="platform=iOS Simulator,id=SIM-1",
            derived=derived,
            sdk="iphonesimulator",
            summary_path=summary,
            gate_scenes=SCENES,
            device_tool=sim.run,
            launcher=sim.launch,
            ledger_path=tmp / "ledger.json",
        )

    def test_capture_pulls_the_apps_frames(self) -> None:
        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t)
            derived, summary = self._fixture(tmp)
            sim = _FakeSimulator(tmp)
            rec = self._capture(tmp, sim, derived, summary)
            self.assertEqual(rec["status"], "PASS", rec["problems"])
            self.assertEqual((rec["method"], rec["method_kind"]), ("in-app-drawable-readback", "in_app_back_buffer"))
            self.assertEqual(sorted(p.name for p in (tmp / "cap" / "screenshots").iterdir()), ["S02_default_CP01.png", "S02_default_CP02.png", "S07_16_CP01.png"])
            self.assertEqual(len(sim.launches), 2)
            self.assertNotIn("SIM-1", json.dumps(rec))  # no device id in the record
            self.assertEqual(deploy_ios.capture_record_problems(rec, tmp / "cap" / "screenshots"), [])
            ident = image_compare.rust_capture_identity(rec)
            self.assertEqual(ident["method_kind"], "in_app_back_buffer")
            self.assertEqual(image_compare.capture_kind_problems(ident, image_compare.unity_capture_identity()), [])

    def test_capture_refuses_missing_or_altered_frames(self) -> None:
        for sim_kwargs, expect in (({"skip": 2}, "checkpoint(s) 2 not reported held"), ({"tamper": True}, "differs from the file the app wrote")):
            with tempfile.TemporaryDirectory() as t:
                tmp = Path(t)
                derived, summary = self._fixture(tmp)
                rec = self._capture(tmp, _FakeSimulator(tmp, **sim_kwargs), derived, summary)
                self.assertEqual(rec["status"], "FAIL")
                self.assertTrue(any(expect in p for p in rec["problems"]), rec["problems"])
                self.assertFalse((tmp / "cap" / "screenshots").exists())

    def test_capture_refuses_another_app(self) -> None:
        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t)
            derived, summary = self._fixture(tmp)
            (derived / "Build" / "Products" / "Release-iphonesimulator" / "WGPU3DBench.app" / "WGPU3DBench").write_bytes(b"rebuilt")
            with self.assertRaisesRegex(RuntimeError, "not the app the build summary records"):
                self._capture(tmp, _FakeSimulator(tmp), derived, summary)

    def test_screen_capture_is_not_compared_with_a_back_buffer(self) -> None:
        screen = image_compare.rust_capture_identity({**SYNTHETIC_RUST_CAPTURE, "method": "xcuitest-test-without-building"})
        self.assertEqual(screen["method_kind"], "screen")
        problems = image_compare.capture_kind_problems(screen, image_compare.unity_capture_identity())
        self.assertTrue(problems and "differ in kind" in problems[0])
        # A 3.1 gate of UI-test screenshots no longer unlocks a comparison.
        r, u = _pair()
        gate = _bound_gate(r[0], u[0])
        gate["binding"]["rust_capture"] = image_compare.rust_capture_identity({**SYNTHETIC_RUST_CAPTURE, "method": "xcuitest-test-without-building"})
        comp = compare.compare_paired_runs(r, u, visual_gate=gate)
        self.assertEqual(comp["status"], "INVALID")
        self.assertTrue(comp["metrics"])  # numbers still shown

    def test_capture_cli_defaults_to_in_app(self) -> None:
        args = cli.build_parser().parse_args(["capture-checkpoints"])
        self.assertEqual((args.method, args.baseline), ("in-app", None))
        app = (BENCH_ROOT / "rust-ios" / "Sources" / "BenchApp" / "BenchApp.swift").read_text(encoding="utf-8")
        runner = (BENCH_ROOT / "rust-ios" / "Sources" / "BenchApp" / "BenchRunner.swift").read_text(encoding="utf-8")
        capture = (BENCH_ROOT / "rust-ios" / "Sources" / "BenchApp" / "DrawableCapture.swift").read_text(encoding="utf-8")
        self.assertIn('"--capture-frames"', app)
        self.assertIn('"method": "in-app-drawable-readback"', runner)
        self.assertIn("NativeMetalHooks", capture)
        self.assertIn("framebufferOnly = false", capture)
        # The file names the app writes are those Unity writes and the gate reads.
        self.assertIn('"%@_%@_CP%02d.png"', runner)


class TestUnityRendererVariants(unittest.TestCase):
    def test_scene_mapping(self) -> None:
        self.assertEqual(unity_variants.required_variant("S07", "16", SPEC), "forward_plus")
        self.assertEqual(unity_variants.required_variant("S07", "64", SPEC), "forward_plus")
        self.assertEqual(unity_variants.required_variant("S07", "5", SPEC), "forward")
        self.assertEqual(unity_variants.required_variant("S09", "1x", SPEC), "forward")
        self.assertEqual(unity_variants.bundle_id("forward_plus", SPEC), "com.wgpu3d.bench.phase0.unity.fplus")
        # Every scene with more local lights than Forward shades per object is mapped to Forward+.
        gen = (BENCH_ROOT / "shared" / "generators" / "generate_scenes.py").read_text(encoding="utf-8")
        counts = {("S07", d): int(n) for d, n in re.findall(r'\("S07", "(\w+)", lambda d: build_s07\(d, "\w+", (\d+)\)\)', gen)}
        self.assertEqual(len(counts), 5)
        self.assertEqual(unity_variants.lights_problems(counts, SPEC), [])
        self.assertTrue(unity_variants.lights_problems({("S07", "16"): 16}, {"unity_renderer": {**unity_variants.FALLBACK, "scenes": {}}}))

    def test_unity_bundle_ids_match_the_editor_script(self) -> None:
        cs = (BENCH_ROOT / "unity" / "Assets" / "Editor" / "BenchmarkBuild.cs").read_text(encoding="utf-8")
        self.assertIn(f'BuildForwardPlusVariant()\n        {{\n            ExportIOS(useForwardPlus: true, bundleId: BenchBundleId("{unity_variants.bundle_id("forward_plus", SPEC)}")', cs)
        self.assertIn(f'bundleId: BenchBundleId("{unity_variants.bundle_id("forward", SPEC)}")', cs)
        self.assertLessEqual(unity_variants.all_bundle_ids(SPEC), deploy_ios.OWN_BUNDLE_IDS)

    def test_compare_refuses_another_variant(self) -> None:
        r, u = _pair(1, scene="S07", density="16")
        gate = _bound_gate(r[0], u[0])
        comp = compare.compare_paired_runs(r, u, visual_gate=gate)  # synthetic Unity runs are Forward
        self.assertEqual(comp["status"], "INVALID")
        self.assertTrue(any("requires forward_plus" in why for why in comp["invalid_reasons"]))
        for run in u:
            run["build"]["renderer_variant"] = "forward_plus"
        # A Forward+ run that does not report the cluster light loop may have shaded 8 lights.
        comp = compare.compare_paired_runs(r, u, visual_gate=_bound_gate(r[0], u[0]))
        self.assertEqual(comp["status"], "INVALID")
        self.assertTrue(any("not cluster" in why for why in comp["invalid_reasons"]), comp["invalid_reasons"])
        for run in u:
            run["render_features"] = {"light_loop": "cluster"}
        comp = compare.compare_paired_runs(r, u, visual_gate=_bound_gate(r[0], u[0]))
        self.assertEqual(comp["status"], "PASS", comp["reason"])

    def test_gate_binds_each_variants_app(self) -> None:
        r, u = _pair(1, scene="S07", density="5")
        fwd = image_compare.unity_build_identity(u[0])
        plus = {**fwd, "build_id": "9" * 64}
        gate = _bound_gate(r[0], u[0], density="16")
        gate["status"] = "NOT_DEFINED"
        gate["binding"]["unity_builds"] = {"forward": fwd, "forward_plus": plus}
        # S07 5 lights runs on the Forward app; the S07 gate's own screenshots came from Forward+.
        self.assertEqual(image_compare.gate_binding_problems(gate, r, u), [])
        u[0]["build"]["renderer_variant"] = "forward_plus"
        self.assertTrue(image_compare.gate_binding_problems(gate, r, u))

    def test_validate_images_records_variant_builds(self) -> None:
        spec = {"min_ssim": 0.99, "min_tile_ssim": 0.95, "max_coverage_delta": 0.05, "scenes": {"S02": {"density": "default", "checkpoints": 1}}}
        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t)
            shots = _write_shots(tmp / "s", {1: (100, 50, 20)})
            ub = {"engine_version": "u", "build_configuration": "Release-NonDevelopment", "build_id": "f" * 64}
            doc = image_compare.validate_images(shots, shots, spec, rust_baseline="B2", unity_build=ub, unity_builds={"forward_plus": {**ub, "build_id": "9" * 64}})
            self.assertEqual(doc["provenance"]["unity_builds"]["forward"], ub)
            self.assertEqual(doc["scenes"]["S02"]["unity_renderer_variant"], "forward")
            self.assertEqual(image_compare.validate_equivalence_document(doc), [])

    def test_unity_build_info_and_run_follow_the_variant(self) -> None:
        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t)
            summary = {
                "status": "PASS",
                "frozen_config": {"unity_version": "6000.7.0f1", "urp_version": "17.7.0", "renderer_variant": "forward"},
                "builds": [
                    {"name": "UnityBench", "bundle_id": "com.wgpu3d.bench.phase0.unity", "app_fingerprint": "a" * 64},
                    {"name": "UnityBench", "renderer_variant": "forward_plus", "bundle_id": "com.wgpu3d.bench.phase0.unity.fplus", "app_fingerprint": "b" * 64},
                ],
            }
            path = tmp / "unity-build-summary.json"
            path.write_text(json.dumps(summary), encoding="utf-8")
            fwd = deploy_ios.unity_build_info(False, path)
            plus = deploy_ios.unity_build_info(False, path, variant="forward_plus")
            self.assertEqual((fwd["build"]["build_id"], fwd["build"]["renderer_variant"]), ("a" * 64, "forward"))
            self.assertEqual((plus["build"]["build_id"], plus["build"]["bundle_id"]), ("b" * 64, "com.wgpu3d.bench.phase0.unity.fplus"))
            with mock.patch.object(deploy_ios, "UNITY_SUMMARY_PATH", path):
                self.assertEqual(deploy_ios.built_unity_variants(), ["forward", "forward_plus"])
                seen: dict = {}
                with mock.patch.object(deploy_ios, "discover_unity_app", return_value=tmp), mock.patch.object(
                    deploy_ios, "_run_device", side_effect=lambda **kw: seen.update(kw) or {"status": "PASS"}
                ):
                    deploy_ios.run_unity_device("S07", "16")
                self.assertEqual(seen["bundle_id"], "com.wgpu3d.bench.phase0.unity.fplus")
                self.assertEqual(seen["build_info"]["renderer_variant"], "forward_plus")
            # A missing Forward+ app is refused before anything runs.
            with mock.patch.object(deploy_ios, "UNITY_SUMMARY_PATH", tmp / "none.json"), mock.patch.object(deploy_ios, "discover_unity_app", return_value=None):
                with self.assertRaisesRegex(RuntimeError, "--renderer-variant forward_plus"):
                    deploy_ios.run_unity_device("S07", "64")

    def test_variant_lookup_ignores_the_last_builds_frozen_config(self) -> None:
        # Bug A/B: after a Forward+ build, frozen_config says forward_plus; the Forward entry of an
        # older summary has no variant. It must stay the Forward app, not pass for Forward+.
        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t)
            summary = {
                "status": "PASS",
                "frozen_config": {"unity_version": "6000.7.0f1", "urp_version": "17.7.0", "renderer_variant": "forward_plus"},
                "builds": [
                    {"name": "UnityBench", "bundle_id": "com.wgpu3d.bench.phase0.unity", "app_fingerprint": "a" * 64, "app_path": str(tmp / "fwd.app")},
                    {"name": "UnityBench", "renderer_variant": "forward_plus", "bundle_id": "com.wgpu3d.bench.phase0.unity.fplus", "app_fingerprint": "b" * 64, "app_path": str(tmp / "plus.app")},
                ],
            }
            path = tmp / "unity-build-summary.json"
            path.write_text(json.dumps(summary), encoding="utf-8")
            (tmp / "plus.app").mkdir()
            fwd = deploy_ios.unity_build_info(False, path)
            plus = deploy_ios.unity_build_info(False, path, variant="forward_plus")
            # B: the Forward app stays identified (the gate's "no app_fingerprint" warning).
            self.assertEqual((fwd["build"]["build_id"], fwd["build"]["renderer_variant"]), ("a" * 64, "forward"))
            self.assertEqual((plus["build"]["build_id"], plus["build"]["bundle_id"]), ("b" * 64, "com.wgpu3d.bench.phase0.unity.fplus"))
            with mock.patch.object(deploy_ios, "UNITY_SUMMARY_PATH", path):
                self.assertEqual(deploy_ios.unity_bench_bundle_id("forward_plus"), "com.wgpu3d.bench.phase0.unity.fplus")
                self.assertEqual(deploy_ios.unity_bench_bundle_id("forward"), "com.wgpu3d.bench.phase0.unity")
                self.assertEqual(deploy_ios.discover_unity_app(variant="forward_plus"), tmp / "plus.app")
                rust_build, unity_build, warnings = cli.gate_build_identities("B2", rust_summary=tmp / "none.json", unity_summary=path)
                self.assertEqual(unity_build["build_id"], "a" * 64)
                self.assertFalse(any("Unity build not identified" in w for w in warnings), warnings)
                builds, variant_warnings = cli.gate_unity_builds(path)
                self.assertEqual(builds["forward_plus"]["build_id"], "b" * 64)
                self.assertEqual(variant_warnings, [])
            with mock.patch.object(deploy_ios, "UNITY_SUMMARY_PATH", path), mock.patch.object(cli.deploy_ios, "BUILD_SUMMARY_PATH", tmp / "none.json"):
                current = cli.current_build_fingerprints()["unity"]
            self.assertEqual(current, {"UnityBench": "a" * 64, "UnityBench[forward_plus]": "b" * 64})
            # The next build writes each kept entry's variant explicitly.
            merged = build_unity_ios.merge_builds(summary, [{"name": "UnityBench", "renderer_variant": "forward_plus", "app_fingerprint": "c" * 64}])
            self.assertEqual([(b["renderer_variant"], b["app_fingerprint"][0]) for b in merged], [("forward", "a"), ("forward_plus", "c")])

    def test_each_variant_installs_and_runs_under_its_own_bundle_id(self) -> None:
        import plistlib

        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t)
            app = tmp / "unity.app"
            app.mkdir()
            with (app / "Info.plist").open("wb") as fh:
                plistlib.dump({"CFBundleIdentifier": "com.wgpu3d.bench.phase0.unity"}, fh)
            self.assertEqual(deploy_ios.app_bundle_identifier(app), "com.wgpu3d.bench.phase0.unity")
            self.assertEqual(build_unity_ios.app_bundle_identifier(app), "com.wgpu3d.bench.phase0.unity")
            self.assertIsNone(deploy_ios.bundle_id_mismatch(app, "com.wgpu3d.bench.phase0.unity"))
            # The Forward app is refused as the Forward+ one: on install and before a run.
            calls: list = []
            with self.assertRaisesRegex(RuntimeError, "not com.wgpu3d.bench.phase0.unity.fplus"):
                deploy_ios.deploy_app(app, udid="X", bundle_id="com.wgpu3d.bench.phase0.unity.fplus", run=lambda *a, **k: calls.append(a))
            self.assertEqual(calls, [])
            summary = {
                "status": "PASS",
                "builds": [{"name": "UnityBench", "renderer_variant": "forward_plus", "bundle_id": "com.wgpu3d.bench.phase0.unity.fplus", "app_fingerprint": "b" * 64, "app_path": str(app)}],
            }
            path = tmp / "unity-build-summary.json"
            path.write_text(json.dumps(summary), encoding="utf-8")
            with mock.patch.object(deploy_ios, "UNITY_SUMMARY_PATH", path), mock.patch.object(deploy_ios, "_run_device") as run_device:
                with self.assertRaisesRegex(RuntimeError, "another renderer variant"):
                    deploy_ios.run_unity_device("S07", "16")
                run_device.assert_not_called()

    def test_forward_plus_light_loop_must_be_cluster(self) -> None:
        self.assertIsNone(unity_variants.light_loop_problem("forward_plus", {"light_loop": "cluster"}))
        self.assertIsNone(unity_variants.light_loop_problem("forward", {"light_loop": "per_object"}))
        self.assertIsNone(unity_variants.light_loop_problem("forward", None))  # older Forward records
        self.assertIn("per-object limit", unity_variants.light_loop_problem("forward_plus", {"light_loop": "per_object"}))
        self.assertIsNotNone(unity_variants.light_loop_problem("forward_plus", None))
        self.assertIsNotNone(unity_variants.light_loop_problem("forward_plus", {"light_loop": "cluster_undeclared"}))
        self.assertIsNotNone(unity_variants.light_loop_problem("forward", {"light_loop": "cluster"}))
        # The app reports the loop (BenchRunner.LightLoop) and the shader declares the keyword.
        cs = (BENCH_ROOT / "unity" / "Assets" / "Scripts" / "BenchRunner.cs").read_text(encoding="utf-8")
        self.assertIn('\\"render_features\\":{\\"light_loop\\":', cs)
        shader = (BENCH_ROOT / "unity" / "Assets" / "Shaders" / "BenchLambert.shader").read_text(encoding="utf-8")
        self.assertIn("#pragma multi_compile_fragment _ _CLUSTER_LIGHT_LOOP", shader)
        self.assertNotIn("multi_compile _ _FORWARD_PLUS", shader)

    def test_run_with_the_wrong_light_loop_is_invalid(self) -> None:
        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t)
            run_id = "r1"
            container = tmp / "runs" / run_id / "device_container"

            def fake_run(cmd, **kw):
                if "copy" in cmd:
                    container.mkdir(parents=True, exist_ok=True)
                    (container / "measurements.json").write_text(
                        json.dumps({"status": "PASS", "metrics": {}, "render_features": {"light_loop": "per_object"}}), encoding="utf-8"
                    )
                return subprocess.CompletedProcess(cmd, 0, "", "")

            with mock.patch.object(deploy_ios, "RUNS_DIR", tmp / "runs"), mock.patch.object(deploy_ios, "make_run_id", return_value=run_id), mock.patch.object(
                deploy_ios, "launch_with_retry", return_value=("", [{"outcome": "launched"}])
            ), mock.patch.object(deploy_ios.subprocess, "run", side_effect=fake_run), mock.patch.object(
                deploy_ios, "read_device_facts", return_value={"model": "iPhone", "product_type": "iPhone19,2", "os_version": "26"}
            ):
                rec = deploy_ios._run_device(
                    engine="unity", baseline_id="U0", engine_version="u", build_configuration="c", bundle_id="com.wgpu3d.bench.phase0.unity.fplus",
                    process_name="unity", scenario="S07", density="16", udid="X", build_info={"renderer_variant": "forward_plus"},
                )
            self.assertEqual(rec["status"], "INVALID")
            self.assertTrue(any("not cluster" in e for e in rec["errors"]), rec["errors"])
            self.assertEqual(rec["render_features"], {"light_loop": "per_object"})

    def test_build_checks_the_kept_light_loop_variant(self) -> None:
        line = "W3D-SHADER-VARIANT shader=WGPU3DBench/Lambert pass=UniversalForward stage=fragment api=Metal keywords=[{}]"
        plus_log = "\n".join([line.format("_CLUSTER_LIGHT_LOOP"), line.format("_CLUSTER_LIGHT_LOOP INSTANCING_ON")])
        problems, kept = unity_variants.shader_variant_problems("forward_plus", plus_log)
        self.assertEqual(problems, [])
        self.assertEqual(kept, [["_CLUSTER_LIGHT_LOOP"], ["_CLUSTER_LIGHT_LOOP", "INSTANCING_ON"]])
        fwd_log = "\n".join([line.format(""), line.format("_ADDITIONAL_LIGHTS")])
        self.assertEqual(unity_variants.shader_variant_problems("forward", fwd_log)[0], [])
        # A Forward+ build without a cluster variant, or with the deprecated keyword, or with no
        # variant lines at all (an editor script without the logger) fails.
        self.assertTrue(unity_variants.shader_variant_problems("forward_plus", fwd_log)[0])
        warn = "Shader warning in 'WGPU3DBench/Lambert': _FORWARD_PLUS shader keyword has been deprecated. Please update"
        self.assertTrue(unity_variants.shader_variant_problems("forward_plus", plus_log + "\n" + warn)[0])
        self.assertTrue(unity_variants.shader_variant_problems("forward_plus", "no variants")[0])

    def test_forward_plus_export_puts_tracked_settings_back(self) -> None:
        with tempfile.TemporaryDirectory() as t:
            repo = Path(t)
            rels = ("a/Pipeline.asset", "a/ProjectSettings.asset")
            for rel in rels:
                (repo / rel).parent.mkdir(parents=True, exist_ok=True)
                (repo / rel).write_bytes(b"committed " + rel.encode())
            snap = build_unity_ios.snapshot_files(rels, repo)
            (repo / rels[0]).write_bytes(b"prefilter keys of forward+")
            self.assertEqual(build_unity_ios.restore_files(snap, repo), [rels[0]])
            self.assertEqual((repo / rels[0]).read_bytes(), b"committed a/Pipeline.asset")
            self.assertEqual(build_unity_ios.restore_files(snap, repo), [])
        self.assertTrue(all(rel.startswith("benchmarks/unity-ios/unity/") for rel in build_unity_ios.VARIANT_RESTORED_FILES))
        self.assertEqual(build_unity_ios.EXPORT_METHODS["forward_plus"], "WGPU3DBench.Editor.BenchmarkBuild.BuildForwardPlusVariant")

    def test_summary_keeps_the_other_variants_apps(self) -> None:
        previous = {"builds": [{"name": "UnityBenchShell", "renderer_variant": "forward"}, {"name": "UnityBench", "app_fingerprint": "a" * 64}]}
        merged = build_unity_ios.merge_builds(previous, [{"name": "UnityBench", "renderer_variant": "forward_plus", "app_fingerprint": "b" * 64}])
        self.assertEqual(len(merged), 3)
        merged = build_unity_ios.merge_builds({"builds": merged}, [{"name": "UnityBench", "renderer_variant": "forward", "app_fingerprint": "c" * 64}])
        self.assertEqual(sorted(b.get("app_fingerprint", "-") for b in merged), ["-", "b" * 64, "c" * 64])

    def test_s07_is_gated(self) -> None:
        self.assertEqual(SPEC["visual_equivalence"]["scenes"]["S07"], {"density": "16", "checkpoints": 1})


if __name__ == "__main__":
    unittest.main()
