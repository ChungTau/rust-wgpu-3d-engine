"""Tests for CLI error handling, run isolation, interval merging, and synthetic report exclusion."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

BENCH_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH_ROOT / "scripts"))
sys.path.insert(0, str(BENCH_ROOT / "scripts" / "capture"))
sys.path.insert(0, str(BENCH_ROOT / "scripts" / "deploy"))
sys.path.insert(0, str(BENCH_ROOT / "scripts" / "reporting"))

import cli  # noqa: E402
import deploy_ios  # noqa: E402
import generate_report  # noqa: E402
import parse_xctrace  # noqa: E402
from test_stats_and_schema import _synthetic_run  # noqa: E402


class TestCliAndReporting(unittest.TestCase):
    def test_cli_rejects_invalid_command(self) -> None:
        with self.assertRaises(SystemExit) as ctx:
            cli.main(["nonexistent-command"])
        self.assertNotEqual(ctx.exception.code, 0)

    def test_unique_run_id_isolation(self) -> None:
        r1 = deploy_ios.make_run_id("rust", "S03", "10000")
        r2 = deploy_ios.make_run_id("rust", "S03", "10000")
        self.assertNotEqual(r1, r2)

    def test_interval_union_never_sums_overlapping_channels(self) -> None:
        # Channel A: 0..10, Channel B: 5..15 -> union must be 15, NOT 20
        self.assertEqual(parse_xctrace.total_union_ns([(0, 10), (5, 15)]), 15)

    def test_synthetic_runs_excluded_from_default_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_root = Path(tmp)
            run_dir = out_root / "runs" / "syn-1"
            run_dir.mkdir(parents=True)
            syn = _synthetic_run("syn-1", "rust")
            (run_dir / "measurements.json").write_text(json.dumps(syn), encoding="utf-8")

            rep_default = generate_report.generate_report(out_root=out_root, allow_synthetic=False)
            self.assertEqual(rep_default["rust_run_count"], 0)

            rep_syn = generate_report.generate_report(out_root=out_root, allow_synthetic=True)
            self.assertEqual(rep_syn["rust_run_count"], 1)

    def test_invalid_runs_excluded_from_report_medians(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_root = Path(tmp)
            valid_dir = out_root / "runs" / "valid-1"
            invalid_dir = out_root / "runs" / "invalid-1"
            valid_dir.mkdir(parents=True)
            invalid_dir.mkdir(parents=True)

            valid = _synthetic_run("valid-1", "rust")
            valid["baseline_id"] = "B0"
            valid["status"] = "PASS"
            valid["metrics"]["gpu_busy_per_frame_ms"] = 2.0

            bad = _synthetic_run("invalid-1", "rust")
            bad["baseline_id"] = "B0"
            bad["status"] = "INVALID"
            bad["errors"] = ["corrupted timer"]
            bad["metrics"]["gpu_busy_per_frame_ms"] = 9999.0

            (valid_dir / "measurements.json").write_text(json.dumps(valid), encoding="utf-8")
            (invalid_dir / "measurements.json").write_text(json.dumps(bad), encoding="utf-8")

            rep = generate_report.generate_report(out_root=out_root, allow_synthetic=False)
            self.assertEqual(rep["rust_run_count"], 1)
            self.assertEqual(rep["invalid_run_count"], 1)
            self.assertEqual(rep["invalid_run_ids"], ["invalid-1"])
            self.assertAlmostEqual(rep["rust_summary_rows"][0]["gpu_busy_ms_median"], 2.0)


if __name__ == "__main__":
    unittest.main()
