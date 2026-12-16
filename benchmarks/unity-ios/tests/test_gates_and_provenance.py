"""Tests for the fail-closed visual-equivalence gate, its schema, explicit trial pairing, undefined
improvements over a zero baseline, legacy-record migration, and build/device provenance."""

from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

BENCH_ROOT = Path(__file__).resolve().parents[1]
for sub in ("analysis", "build", "deploy", "capture", "reporting"):
    sys.path.insert(0, str(BENCH_ROOT / "scripts" / sub))
sys.path.insert(0, str(BENCH_ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_rust_ios  # noqa: E402
import cli  # noqa: E402
import compare  # noqa: E402
import deploy_ios  # noqa: E402
import generate_report  # noqa: E402
import image_compare  # noqa: E402
import stats  # noqa: E402
from test_stats_and_schema import PASS_GATE, _synthetic_run  # noqa: E402

GATE_SPEC = {
    "min_ssim": 0.99,
    "min_tile_ssim": 0.95,
    "max_coverage_delta": 0.05,
    "scenes": {"S02": {"density": "default", "checkpoints": 2}},
}


def _pattern(w: int, h: int, color: tuple[int, int, int] | None) -> bytes:
    buf = bytearray()
    for y in range(h):
        for x in range(w):
            inside = color is not None and 8 <= x < 24 and 8 <= y < 24
            buf += bytes((*(color if inside else (59, 62, 72)), 255))  # type: ignore[misc]
    return bytes(buf)


def _write_shots(root: Path, colors: dict[int, tuple[int, int, int] | None]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for cp, color in colors.items():
        image_compare.encode_png_rgba(root / f"S02_default_CP{cp:02d}.png", 32, 32, _pattern(32, 32, color))
    return root


def _gate_doc(tmp: Path, unity: dict, rust: dict, baseline: str = "B1") -> dict:
    u = _write_shots(tmp / "unity", unity)
    r = _write_shots(tmp / "rust", rust)
    return image_compare.validate_images(r, u, GATE_SPEC, rust_baseline=baseline, diffs_dir=tmp / "diffs", path_root=tmp)


class TestVisualGate(unittest.TestCase):
    def test_validate_images_pass_and_schema(self) -> None:
        with tempfile.TemporaryDirectory() as t:
            doc = _gate_doc(Path(t), {1: (200, 80, 40), 2: (40, 200, 80)}, {1: (200, 80, 40), 2: (40, 200, 80)})
            self.assertEqual(doc["status"], "PASS")
            self.assertEqual(image_compare.validate_equivalence_document(doc), [])
            entry = doc["scenes"]["S02"]
            self.assertEqual((entry["count"], entry["passed"], entry["expected_checkpoints"]), (2, 2, 2))
            # Provenance is relative to path_root: no absolute paths in the document.
            self.assertFalse(json.dumps(doc).count(t))

    def test_one_failing_pair_fails_scene_and_document(self) -> None:
        with tempfile.TemporaryDirectory() as t:
            doc = _gate_doc(Path(t), {1: (200, 80, 40), 2: (40, 200, 80)}, {1: (200, 80, 40), 2: None})
            self.assertEqual(doc["scenes"]["S02"]["status"], "FAIL")
            self.assertEqual(doc["status"], "FAIL")
            self.assertEqual(doc["scenes"]["S02"]["failed"], ["S02_default_CP02.png"])

    def test_missing_checkpoint_fails(self) -> None:
        with tempfile.TemporaryDirectory() as t:
            doc = _gate_doc(Path(t), {1: (200, 80, 40), 2: (40, 200, 80)}, {1: (200, 80, 40)})
            self.assertEqual(doc["scenes"]["S02"]["status"], "FAIL")
            self.assertIn("missing", doc["scenes"]["S02"]["reason"])

    def _load(self, tmp: Path, content: object | str | None, scene: str = "S02", density: str | None = "default", baseline: str = "B1") -> dict:
        path = tmp / "visual-equivalence-b1.json"
        if content is None:
            path.unlink(missing_ok=True)
        else:
            path.write_text(content if isinstance(content, str) else json.dumps(content), encoding="utf-8")
        return image_compare.load_visual_gate(path, scene, density, baseline, GATE_SPEC)

    def test_gate_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t)
            good = _gate_doc(tmp, {1: (200, 80, 40), 2: (40, 200, 80)}, {1: (200, 80, 40), 2: (40, 200, 80)})
            self.assertEqual(self._load(tmp, good)["status"], "PASS")
            self.assertEqual(self._load(tmp, None)["status"], "MISSING")
            self.assertEqual(self._load(tmp, "{not json")["status"], "UNREADABLE")
            legacy = {"pairs": [{"status": "PASS", "file": "S02_default_CP01.png", "ssim": 1.0}]}
            self.assertEqual(self._load(tmp, legacy)["status"], "SCHEMA_ERROR")
            wrong = dict(good, schema="something-else")
            self.assertEqual(self._load(tmp, wrong)["status"], "SCHEMA_ERROR")
            self.assertEqual(self._load(tmp, good, baseline="B0")["status"], "MISMATCH")
            self.assertEqual(self._load(tmp, good, scene="S03")["status"], "NOT_DEFINED")
            self.assertEqual(self._load(tmp, good, density="4x")["status"], "NOT_DEFINED")
            # A document that claims PASS while a pair fails is rejected, not trusted.
            forged = copy.deepcopy(good)
            forged["scenes"]["S02"]["pairs"][1]["status"] = "FAIL"
            self.assertEqual(self._load(tmp, forged)["status"], "SCHEMA_ERROR")
            failing = _gate_doc(tmp / "f", {1: (200, 80, 40), 2: (40, 200, 80)}, {1: (200, 80, 40), 2: None})
            self.assertEqual(self._load(tmp, failing)["status"], "FAIL")
            # A failing gate stays FAIL for other densities too.
            self.assertEqual(self._load(tmp, failing, density="4x")["status"], "FAIL")

    def test_legacy_pairs_file_makes_comparison_invalid(self) -> None:
        with tempfile.TemporaryDirectory() as t:
            path = Path(t) / "visual-equivalence-b1.json"
            path.write_text(json.dumps({"pairs": [{"status": "PASS", "file": "S02_default_CP01.png"}]}), encoding="utf-8")
            gate = image_compare.load_visual_gate(path, "S02", "default", "B1", GATE_SPEC)
            r = [_synthetic_run("r1", "rust", pair_id="p1")]
            u = [_synthetic_run("u1", "unity", pair_id="p1")]
            comp = compare.compare_paired_runs(r, u, visual_gate=gate)
            self.assertEqual(comp["status"], "INVALID")
            self.assertFalse(comp["headline_valid"])
            self.assertIn("SCHEMA_ERROR", comp["reason"])

    def test_every_non_pass_gate_invalidates(self) -> None:
        r = [_synthetic_run("r1", "rust", pair_id="p1")]
        u = [_synthetic_run("u1", "unity", pair_id="p1")]
        for status in ("FAIL", "MISSING", "UNREADABLE", "SCHEMA_ERROR", "MISMATCH"):
            comp = compare.compare_paired_runs(r, u, visual_gate={"status": status, "reason": "x"})
            self.assertEqual(comp["status"], "INVALID", status)
        self.assertEqual(compare.compare_paired_runs(r, u, visual_gate=None)["status"], "INVALID")
        ok = compare.compare_paired_runs(r, u, visual_gate=PASS_GATE)
        self.assertEqual(ok["status"], "PASS")
        self.assertTrue(ok["headline_valid"])
        nd = compare.compare_paired_runs(r, u, visual_gate={"status": "NOT_DEFINED", "reason": "no gate"})
        self.assertEqual(nd["status"], "PROVISIONAL")
        self.assertFalse(nd["headline_valid"])

    def test_pure_python_fallback_agrees_with_numpy(self) -> None:
        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t)
            a, b = tmp / "a.png", tmp / "b.png"
            image_compare.encode_png_rgba(a, 32, 32, _pattern(32, 32, (200, 80, 40)))
            image_compare.encode_png_rgba(b, 32, 32, _pattern(32, 32, (190, 90, 40)))
            saved = image_compare.np
            try:
                image_compare.np = None
                slow = image_compare.compare_images(a, b)
            finally:
                image_compare.np = saved
            if saved is None:
                self.skipTest("numpy not installed; only the fallback is available")
            fast = image_compare.compare_images(a, b)
            self.assertEqual(slow["status"], fast["status"])
            for key in ("ssim", "min_tile_ssim", "mae", "coverage_delta"):
                self.assertAlmostEqual(slow[key], fast[key], places=4, msg=key)

    def test_checkpoint_key_parses_xcresult_names(self) -> None:
        self.assertEqual(image_compare.checkpoint_key("S09_1x_CP03_0_ABCD-1234.png"), ("S09", "1x", 3))
        self.assertEqual(image_compare.checkpoint_key("S02_default_CP04.png"), ("S02", "default", 4))
        self.assertIsNone(image_compare.checkpoint_key("screenshot.png"))


class TestComparisonChecks(unittest.TestCase):
    def test_device_checked_on_every_run(self) -> None:
        r = [_synthetic_run("r1", "rust", pair_id="p1"), _synthetic_run("r2", "rust", pair_id="p2")]
        u = [_synthetic_run("u1", "unity", pair_id="p1"), _synthetic_run("u2", "unity", pair_id="p2")]
        u[1]["device"]["product_type"] = "iPhone14,5"
        self.assertIn("Device", compare.compare_paired_runs(r, u, visual_gate=PASS_GATE)["reason"])
        u[1]["device"]["product_type"] = "iPhone19,2"
        u[1]["os_version"] = "26.6"
        self.assertEqual(compare.compare_paired_runs(r, u, visual_gate=PASS_GATE)["status"], "INVALID")

    def test_unknown_device_invalid(self) -> None:
        r = [_synthetic_run("r1", "rust", pair_id="p1")]
        u = [_synthetic_run("u1", "unity", pair_id="p1")]
        for run in r + u:
            run["device"]["product_type"] = "unknown"
        self.assertIn("unknown", compare.compare_paired_runs(r, u, visual_gate=PASS_GATE)["reason"])

    def test_manifest_hash_checked_on_every_run(self) -> None:
        r = [_synthetic_run("r1", "rust", pair_id="p1"), _synthetic_run("r2", "rust", pair_id="p2")]
        u = [_synthetic_run("u1", "unity", pair_id="p1"), _synthetic_run("u2", "unity", pair_id="p2")]
        r[1]["scene_manifest_hash"] = "different"
        comp = compare.compare_paired_runs(r, u, visual_gate=PASS_GATE)
        self.assertEqual(comp["status"], "INVALID")
        self.assertIn("manifest hash", comp["reason"])

    def test_pairs_by_pair_id_not_position(self) -> None:
        r = [_synthetic_run("r-a", "rust", pair_id="p2"), _synthetic_run("r-b", "rust", pair_id="p1")]
        u = [_synthetic_run("u-a", "unity", pair_id="p1", order="BA"), _synthetic_run("u-b", "unity", pair_id="p2", order="BA")]
        r[0]["metrics"]["gpu_busy_per_frame_ms"] = 3.0  # pair p2
        r[1]["metrics"]["gpu_busy_per_frame_ms"] = 1.0  # pair p1
        u[0]["metrics"]["gpu_busy_per_frame_ms"] = 10.0  # pair p1
        u[1]["metrics"]["gpu_busy_per_frame_ms"] = 30.0  # pair p2
        comp = compare.compare_paired_runs(r, u, visual_gate=PASS_GATE)
        self.assertEqual(comp["pair_ids"], ["p1", "p2"])
        self.assertEqual(comp["rust_run_ids"], ["r-b", "r-a"])
        self.assertEqual(comp["unity_run_ids"], ["u-a", "u-b"])
        self.assertEqual(comp["metrics"]["gpu_busy_per_frame_ms"]["rust_values"], [1.0, 3.0])
        self.assertEqual(comp["metrics"]["gpu_busy_per_frame_ms"]["unity_values"], [10.0, 30.0])

    def test_unpaired_runs_are_not_compared(self) -> None:
        r = [_synthetic_run("r1", "rust")]
        u = [_synthetic_run("u1", "unity")]
        comp = compare.compare_paired_runs(r, u, visual_gate=PASS_GATE)
        self.assertEqual(comp["status"], "INVALID")
        self.assertEqual(len(comp["pairing_problems"]), 2)
        pairs, problems = compare.pair_runs(
            [_synthetic_run("r1", "rust", pair_id="p1"), _synthetic_run("r2", "rust", pair_id="p1")],
            [_synthetic_run("u1", "unity", pair_id="p1")],
        )
        self.assertEqual(pairs, [])
        self.assertIn("2 Rust", problems[0])

    def test_extra_unpaired_run_makes_comparison_provisional(self) -> None:
        r = [_synthetic_run("r1", "rust", pair_id="p1"), _synthetic_run("r2", "rust")]
        u = [_synthetic_run("u1", "unity", pair_id="p1")]
        comp = compare.compare_paired_runs(r, u, visual_gate=PASS_GATE)
        self.assertEqual(comp["status"], "PROVISIONAL")
        self.assertEqual(comp["n_pairs"], 1)

    def test_dirty_rust_build_is_provisional(self) -> None:
        r = [_synthetic_run("r1", "rust", pair_id="p1")]
        r[0]["build"]["git_dirty"] = True
        u = [_synthetic_run("u1", "unity", pair_id="p1")]
        # A gate bound to this (dirty) build: the comparison is PROVISIONAL, not PASS.
        gate = copy.deepcopy(PASS_GATE)
        gate["binding"]["rust_build"] = image_compare.rust_build_identity(r[0]["build"])
        self.assertEqual(compare.compare_paired_runs(r, u, visual_gate=gate)["status"], "PROVISIONAL")
        # The clean build's gate is no evidence for the dirty build.
        self.assertEqual(compare.compare_paired_runs(r, u, visual_gate=PASS_GATE)["status"], "INVALID")


class TestZeroBaseline(unittest.TestCase):
    def test_zero_unity_median_is_undefined_not_zero(self) -> None:
        ci = stats.paired_bootstrap_ci([0.01, 0.02, 0.0], [0.0, 0.0, 0.0], resamples=200)
        self.assertIsNone(ci["improvement_median_ratio"])
        self.assertFalse(ci["improvement_defined"])
        self.assertAlmostEqual(ci["median_difference"], 0.01)
        self.assertIsNone(ci["ci95_low"])

    def test_zero_pairs_are_kept(self) -> None:
        ci = stats.paired_bootstrap_ci([1.0, 1.0, 1.0], [0.0, 2.0, 2.0], resamples=200)
        self.assertEqual(ci["n"], 3)
        self.assertAlmostEqual(ci["improvement_median_ratio"], 0.5)

    def test_bootstrap_with_undefined_resamples_has_no_ci(self) -> None:
        ci = stats.paired_bootstrap_ci([1.0] * 5, [0.0, 0.0, 1.0, 2.0, 2.0], resamples=500, seed=3)
        self.assertTrue(ci["improvement_defined"])
        self.assertIsNone(ci["ci95_low"])
        self.assertIn("CI undefined", ci["note"])

    def test_comparison_and_report_say_undefined(self) -> None:
        r = [_synthetic_run(f"r{i}", "rust", pair_id=f"p{i}") for i in range(3)]
        u = [_synthetic_run(f"u{i}", "unity", pair_id=f"p{i}") for i in range(3)]
        for run in r:
            run["metrics"]["missed_deadline_rate"] = 0.01
        comp = compare.compare_paired_runs(r, u, visual_gate=PASS_GATE)
        m = comp["metrics"]["missed_deadline_rate"]
        self.assertEqual(m["status"], "UNDEFINED")
        self.assertIsNone(m["improvement"])
        self.assertAlmostEqual(m["median_difference"], 0.01)
        self.assertEqual(generate_report._improvement_str(None, 0.01, 0.0), "undefined (Unity value 0)")
        self.assertEqual(generate_report._improvement_str(None, None, 0.0), "NOT_MEASURED")


class TestMemoryMigration(unittest.TestCase):
    def test_legacy_memory_field_split_by_engine(self) -> None:
        u = {"engine": "unity", "metrics": {"peak_resident_mb": 260.0}}
        r = {"engine": "rust", "metrics": {"peak_resident_mb": 40.0}}
        compare.migrate_legacy_record(u)
        compare.migrate_legacy_record(r)
        self.assertEqual(u["metrics"], {"phys_footprint_peak_mb": 260.0})
        self.assertEqual(r["metrics"], {"peak_rss_mb": 40.0})
        self.assertNotIn(compare.MEMORY_METRIC, r["metrics"])

    def test_legacy_rust_memory_is_not_compared(self) -> None:
        r = [_synthetic_run("r1", "rust", pair_id="p1")]
        u = [_synthetic_run("u1", "unity", pair_id="p1")]
        r[0]["metrics"].pop("phys_footprint_peak_mb")
        r[0]["metrics"]["peak_resident_mb"] = 40.0
        compare.migrate_legacy_record(r[0])
        comp = compare.compare_paired_runs(r, u, visual_gate=PASS_GATE)
        self.assertEqual(comp["metrics"][compare.MEMORY_METRIC]["status"], "NOT_MEASURED")

    def test_schema_versions(self) -> None:
        rec = _synthetic_run("r1", "rust")
        self.assertEqual(compare.validate_run_result(rec), [])
        rec["schema_version"] = "1.0.0"
        self.assertEqual(compare.validate_run_result(rec), [])
        rec["schema_version"] = "2.0.0"
        self.assertTrue(compare.validate_run_result(rec))


class TestBuildProvenance(unittest.TestCase):
    def test_default_profile_read_from_script(self) -> None:
        with tempfile.TemporaryDirectory() as t:
            script = Path(t) / "build.sh"
            script.write_text('#!/bin/bash\n# comment\ndefault_profile="dist-example"\nprofile="$default_profile"\n', encoding="utf-8")
            self.assertEqual(build_rust_ios.read_default_profile(script), "dist-example")
            script.write_text("#!/bin/bash\n", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                build_rust_ios.read_default_profile(script)
        # The real script names a profile (dist-naga-z on main at the time of writing).
        self.assertTrue(build_rust_ios.read_default_profile())

    def test_profile_from_build_output(self) -> None:
        out = "==> Building engine-ffi (profile dist-naga-z; iOS 15.0; macOS 12.0)\n--> aarch64-apple-ios\n"
        self.assertEqual(build_rust_ios.profile_from_build_output(out), "dist-naga-z")
        self.assertIsNone(build_rust_ios.profile_from_build_output("nothing"))

    def test_baseline_from_full_sha(self) -> None:
        with tempfile.TemporaryDirectory() as t:
            spec = Path(t) / "spec.json"
            spec.write_text(json.dumps({"rust_baselines": {"_comment": "x", "B0": "a" * 40, "B1": "b" * 40}}), encoding="utf-8")
            self.assertEqual(build_rust_ios.resolve_baseline("b" * 40, None, spec), ("B1", True))
            # A short-SHA prefix is not a match.
            self.assertEqual(build_rust_ios.resolve_baseline("b" * 7, None, spec), (None, False))
            self.assertEqual(build_rust_ios.resolve_baseline("c" * 40, None, spec), (None, False))
            self.assertEqual(build_rust_ios.resolve_baseline("c" * 40, "B1", spec), ("B1", False))
            with self.assertRaises(RuntimeError):
                build_rust_ios.resolve_baseline("a" * 40, "B1", spec)

    def test_porcelain_paths(self) -> None:
        text = " M crates/engine-ios/src/api.rs\nR  old.rs -> new.rs\n?? benchmarks/x.py\n"
        self.assertEqual(build_rust_ios.parse_porcelain(text), ["crates/engine-ios/src/api.rs", "new.rs", "benchmarks/x.py"])
        self.assertEqual(build_rust_ios.parse_porcelain(""), [])

    def test_run_labels_come_from_build_summary(self) -> None:
        with tempfile.TemporaryDirectory() as t:
            path = Path(t) / "rust-build-summary.json"
            with self.assertRaises(RuntimeError):
                deploy_ios.load_rust_build_info(path)
            path.write_text(json.dumps({"baseline_id": "B1", "git_head": "2b27ad8", "xcframework_profile": "dist-naga-z"}), encoding="utf-8")
            with self.assertRaises(RuntimeError):  # pre-provenance summary
                deploy_ios.load_rust_build_info(path)
            good = {
                "baseline_id": "B1",
                "baseline_registered": True,
                "git": {"sha": "b" * 40, "engine_dirty": False, "engine_dirty_paths": [], "suite_dirty": True},
                "xcframework": {"profile": "dist-naga-z", "profile_source": "--release", "lto_check": {"status": "passed"}},
            }
            path.write_text(json.dumps(good), encoding="utf-8")
            self.assertEqual(deploy_ios.load_rust_build_info(path)["xcframework"]["profile"], "dist-naga-z")

    def test_device_facts_are_read_not_assumed(self) -> None:
        details = {
            "info": {"outcome": "success"},
            "result": {
                "deviceProperties": {"osVersionNumber": "27.2.1", "name": "Phone"},
                "hardwareProperties": {"productType": "iPhone19,2", "marketingName": "iPhone 18 Pro"},
            },
        }
        self.assertEqual(
            deploy_ios.parse_device_details(details),
            {"model": "iPhone 18 Pro", "product_type": "iPhone19,2", "os_version": "27.2.1"},
        )
        self.assertEqual(
            deploy_ios.parse_device_details({}),
            {"model": "unknown", "product_type": "unknown", "os_version": "unknown"},
        )


class TestReportAndCli(unittest.TestCase):
    def _write_run(self, root: Path, rec: dict) -> None:
        d = root / "runs" / rec["run_id"]
        d.mkdir(parents=True)
        (d / "measurements.json").write_text(json.dumps(rec), encoding="utf-8")

    def test_report_headline_invalid_without_gate(self) -> None:
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            for engine, rid in (("rust", "r1"), ("unity", "u1")):
                rec = _synthetic_run(rid, engine, pair_id="p1")
                rec["baseline_id"] = "B1" if engine == "rust" else "U0"
                rec["scenario"], rec["scene_density"] = "S02", "default"
                self._write_run(root, rec)
            (root / "comparisons").mkdir()
            (root / "comparisons" / "visual-equivalence-b1.json").write_text(json.dumps({"pairs": []}), encoding="utf-8")
            rep = generate_report.generate_report(out_root=root)
            self.assertFalse(rep["headline_valid"])
            self.assertEqual(rep["paired_render_rows"][0]["visual_gate"], "SCHEMA_ERROR")
            md = (root / "reports" / "phase0-report.md").read_text(encoding="utf-8")
            self.assertIn("Headline numbers: INVALID", md)
            self.assertIn("| INVALID |", md)

    def test_cli_has_gate_and_pairing_commands(self) -> None:
        parser = cli.build_parser()
        args = parser.parse_args(["validate-images", "--baseline", "B0"])
        self.assertEqual(args.baseline, "B0")
        args = parser.parse_args(["run", "--scene", "S09", "--engine", "rust", "--pair-id", "p1", "--pair-order", "BA"])
        self.assertEqual(
            cli._trial_arg(args.pair_id, args.pair_order, "unity"),
            {"pair_id": "p1", "order": "BA", "position": 1, "kind": "cross_engine", "side": "B"},
        )
        self.assertIsNone(cli._trial_arg(None, None, "rust"))
        self.assertEqual(parser.parse_args(["deploy", "--engine", "unity", "--scheme", "UnityBench"]).scheme, "UnityBench")


if __name__ == "__main__":
    unittest.main()
