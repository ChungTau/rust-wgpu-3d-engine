"""Tests for statistics, result schema validation, and paired comparisons."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

BENCH_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH_ROOT / "scripts" / "analysis"))

import compare  # noqa: E402
import stats  # noqa: E402


# The builds of the synthetic runs, and a PASS gate bound to them (as load_visual_gate returns it
# for a schema 3 file): compare checks every run against the gate's binding.
SYNTHETIC_RUST_BUILD = {
    "git_sha": "b" * 40,
    "git_dirty": False,
    "xcframework_profile": "dist-naga-z",
    "xcframework_provenance": "built",
    "built_utc": "2026-01-01T00:00:00+00:00",
    "app_fingerprint": "c" * 64,
}
# What `benchmark capture-checkpoints` records for screenshots taken by that Release app.
SYNTHETIC_RUST_CAPTURE = {"method": "in-app-drawable-readback", "method_kind": "in_app_back_buffer", "configuration": "Release", "app_fingerprint": "c" * 64}
SYNTHETIC_UNITY_BUILD = {"build_id": "f" * 64, "app": "UnityBench", "renderer_variant": "forward"}
PASS_GATE = {
    "status": "PASS",
    "reason": "equivalent",
    "scene": "S03",
    "binding": {
        "rust_build": {
            "git_sha": "b" * 40,
            "xcframework_profile": "dist-naga-z",
            "engine_dirty": False,
            "xcframework_verified": True,
            "build_instance": None,
            "app_fingerprint": "c" * 64,
        },
        "unity_build": {"engine_version": "synthetic", "build_configuration": "Release", "build_id": "f" * 64},
        "rust_capture": dict(SYNTHETIC_RUST_CAPTURE),
        "scene_manifest_hash": "abc123",
        "density": "10000",
    },
}


def _synthetic_run(
    run_id: str,
    engine: str,
    status: str = "PASS",
    p50: float = 16.6,
    pair_id: str | None = None,
    order: str = "AB",
) -> dict:
    rec = {
        "schema_version": "1.1.0",
        "run_id": run_id,
        "baseline_id": "SYNTHETIC",
        "engine": engine,
        "engine_version": "synthetic",
        "build_configuration": "Release",
        "suite_version": "0.1.0",
        "scenario": "S03",
        "scene_density": "10000",
        "scene_manifest_hash": "abc123",
        "asset_hashes": {},
        "device": {"model": "SyntheticPhone", "product_type": "iPhone19,2", "reality": "simulated"},
        "os_version": "27.2",
        "render_settings": {"target_fps": 60, "msaa": 4, "render_scale": 1.0, "dynamic_resolution": False, "color_space": "srgb_target_linear_math"},
        "workload_duration_s": 10.0,
        "measurement_method": "synthetic_fixture",
        "thermal_state": {"initial": "nominal", "final": "nominal", "max_observed": "nominal"},
        "status": status,
        "affected_findings": [],
        "metrics": {
            "frame_interval_p50_ms": p50,
            "frame_interval_p95_ms": p50 + 0.5,
            "frame_interval_p99_ms": p50 + 1.0,
            "gpu_busy_per_frame_ms": 2.0 if engine == "rust" else 2.5,
            "cpu_process_time_per_frame_ms": 1.0 if engine == "rust" else 1.5,
            "delivered_fps": 60.0,
            "missed_deadline_rate": 0.0,
            "phys_footprint_peak_mb": 42.0,
        },
        "errors": [],
        "evidence_paths": [],
        "build": dict(SYNTHETIC_RUST_BUILD if engine == "rust" else SYNTHETIC_UNITY_BUILD),
    }
    if pair_id is not None:
        rec["trial"] = {"pair_id": pair_id, "order": order, "position": 1}
    return rec


class TestStatsAndSchema(unittest.TestCase):
    def test_percentiles_and_missing_values(self) -> None:
        self.assertIsNone(stats.summarize_samples([])["p50"])
        s = stats.summarize_samples([10.0, 20.0, 30.0, 40.0, 50.0])
        self.assertEqual(s["p50"], 30.0)
        self.assertAlmostEqual(s["p95"], 48.0, places=5)

    def test_relative_improvement_formulas(self) -> None:
        self.assertAlmostEqual(stats.relative_improvement(8.0, 10.0, higher_is_better=False), 0.2, places=6)
        self.assertAlmostEqual(stats.relative_improvement(12.0, 10.0, higher_is_better=True), 0.2, places=6)
        self.assertIsNone(stats.relative_improvement(None, 10.0))
        self.assertIsNone(stats.relative_improvement(5.0, 0.0))

    def test_paired_bootstrap_ci_deterministic(self) -> None:
        r = [1.8, 1.9, 2.0, 1.85, 1.95]
        u = [2.5, 2.6, 2.55, 2.45, 2.6]
        c1 = stats.paired_bootstrap_ci(r, u, higher_is_better=False, resamples=500, seed=7)
        c2 = stats.paired_bootstrap_ci(r, u, higher_is_better=False, resamples=500, seed=7)
        self.assertEqual(c1, c2)
        self.assertGreater(c1["improvement_median_ratio"], 0.2)
        self.assertLess(c1["ci95_low"], c1["ci95_high"])

    def test_frame_interval_deadline_gate(self) -> None:
        good = [16.67] * 100
        self.assertTrue(stats.analyze_frame_intervals(good, target_fps=60)["passes_1pct_gate"])
        bad = [16.67] * 95 + [33.34] * 5
        self.assertFalse(stats.analyze_frame_intervals(bad, target_fps=60)["passes_1pct_gate"])

    def test_schema_validation_and_negative_rejection(self) -> None:
        valid = _synthetic_run("r1", "rust")
        self.assertEqual(compare.validate_run_result(valid), [])
        broken = dict(valid)
        del broken["scene_manifest_hash"]
        self.assertTrue(compare.validate_run_result(broken))

    def test_failed_image_validation_invalidates_comparison(self) -> None:
        r = [_synthetic_run("r1", "rust", pair_id="p1")]
        u = [_synthetic_run("u1", "unity", pair_id="p1")]
        comp = compare.compare_paired_runs(r, u, visual_gate={"status": "FAIL", "reason": "ssim 0.85 < 0.99"})
        self.assertEqual(comp["status"], "INVALID")
        self.assertFalse(comp["headline_valid"])

    def test_missing_unity_blocks_comparison(self) -> None:
        r = [_synthetic_run("r1", "rust")]
        comp = compare.compare_paired_runs(r, [], visual_gate=PASS_GATE)
        self.assertEqual(comp["status"], "BLOCKED")
        self.assertFalse(comp["headline_valid"])


if __name__ == "__main__":
    unittest.main()
