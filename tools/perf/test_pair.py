"""Focused tests for validation and alternating comparisons without a GPU."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import pair


SOURCE_A = "a" * 64
SOURCE_B = "b" * 64


def fixture(value=100, source=SOURCE_A):
    scene = {"name": "test", "moving_camera": True, "edits_per_frame": 0}
    frames = []
    for ordinal in range(192, 320):
        frames.append({
            "ordinal": ordinal,
            "setter_encode_ns": value + 10,
            "encode_ns": value,
            "flush_submit_wait_ns": 99,
            pair.GPU_TIME: None,
            "allocations": None,
            **{key: 0 for key in pair.COUNTS},
        })
    return {
        "schema": 1,
        "source_fingerprint": source,
        "release": True,
        "scene": scene,
        "scene_fingerprint": pair.scene_fingerprint(scene),
        "final_rgba8_checksum": "fnv1a64:1111111111111111",
        "next_rgba8_checksum": "fnv1a64:2222222222222222",
        "adapter": {"backend": "Metal"},
        "effective_features": 0,
        "effective_msaa": 1,
        "warmup": 192,
        "samples": 128,
        "allocation_scope": None,
        "timestamp_status": "unsupported",
        "summary": {
            **{key: {"p50": frames[0][key], "p95": frames[0][key]} for key in pair.CPU_TIMES},
            pair.GPU_TIME: None,
        },
        "frames": frames,
    }


def executable(path, record):
    path.write_text(f"#!/usr/bin/env python3\nprint({json.dumps(record)!r})\n", encoding="utf-8")
    path.chmod(0o700)
    return path


class PairTests(unittest.TestCase):
    def test_targeted_occlusion_requires_eligible_draws_and_separate_diagnostics(self):
        record = fixture()
        record["scene"].update(
            name="occlusion", occlusion=True, count=1000, width=96, height=192,
            occlusion_visibility="heavily-hidden", occlusion_batches="short",
        )
        record["scene_fingerprint"] = pair.scene_fingerprint(record["scene"])
        for frame in record["frames"]:
            frame.update(draw_calls=33, occlusion_culled_draws=33, instances=1001, occlusion_tested_instances=1001)
        self.assertEqual(pair.validate(record)["occlusion_culled_draws"]["p50"], 33)
        diag = json.loads(json.dumps(record))
        diag.update(
            timestamp_status="disabled",
            occlusion_diagnostics={"tested": 1001, "first": 65, "second": 0, "main": 65},
        )
        pair.validate(diag)
        with self.assertRaisesRegex(ValueError, "occlusion diagnostics differ"):
            pair.check_match(dict(diag, timestamp_status="unsupported"), record)
        diag["occlusion_diagnostics"].update(first=950, main=950)
        with self.assertRaisesRegex(ValueError, "diagnostic ratio differed"):
            pair.validate(diag)
        record["frames"][50].update(occlusion_culled_draws=2)
        with self.assertRaisesRegex(ValueError, "targeted occlusion instancing inactive"):
            pair.validate(record)
        with self.assertRaisesRegex(ValueError, "must run outside paired"):
            pair.run_pairs(None, ["--occlusion-counts"])

    def test_targeted_shadow_requires_drawn_casters_and_lights(self):
        record = fixture()
        record["scene"].update(
            name="shadows", shadows=True, local_shadows=True, wide_lights=False,
            count=4, shadow_receiver="half",
        )
        record["scene_fingerprint"] = pair.scene_fingerprint(record["scene"])
        for frame in record["frames"]:
            frame.update(
                instances=5, shadow_draw_calls=8, local_shadow_draw_calls=4,
                shadow_casters=4, local_shadow_casters=4, local_shadow_lights=4,
            )
        self.assertEqual(pair.validate(record)["local_shadow_lights"]["p95"], 4)
        record["frames"][-1]["local_shadow_draw_calls"] = 0
        with self.assertRaisesRegex(ValueError, "targeted shadow passes inactive"):
            pair.validate(record)

    def test_separates_first_reveal_and_matches_its_pixels(self):
        baseline = fixture()
        baseline["scene"]["reveal"] = True
        baseline["scene_fingerprint"] = pair.scene_fingerprint(baseline["scene"])
        baseline["reveal"] = {
            "seed_frames": [{"ordinal": 190}, {"ordinal": 191}],
            "frame": {"ordinal": 192},
            "rgba8_checksum": "fnv1a64:3333333333333333",
        }
        for frame in baseline["frames"]:
            frame["ordinal"] += 1
        self.assertEqual(pair.validate(baseline)["encode_ns"]["p95"], 100)
        changed = json.loads(json.dumps(baseline))
        changed["reveal"]["rgba8_checksum"] = "fnv1a64:4444444444444444"
        with self.assertRaisesRegex(ValueError, "first reveal rgba8_checksum differs"):
            pair.check_match(changed, baseline)
        changed["reveal"]["frame"]["ordinal"] += 1
        with self.assertRaisesRegex(ValueError, "wrong first reveal ordinal"):
            pair.validate(changed)
        changed = json.loads(json.dumps(baseline))
        changed["frames"][0]["ordinal"] -= 1
        with self.assertRaisesRegex(ValueError, "missing or out-of-order frame at ordinal 193"):
            pair.validate(changed)

    def test_r4_counters_and_setter_allocations_allow_legacy_runs(self):
        legacy = fixture()
        record = fixture()
        record["allocation_scope"] = pair.ALLOC_SCOPE
        for frame in record["frames"]:
            frame.update(
                parity=frame["ordinal"] % 2,
                nodes_drawn=1,
                flushed_upload_bytes=800_192,
                flushed_buffer_writes=2,
                flushed_texture_writes=0,
                allocations={"alloc": 7, "realloc": 1, "requested_bytes": 480},
                setter_allocations={"alloc": 2, "realloc": 0, "requested_bytes": 128},
            )
        quantiles = pair.validate(record)
        self.assertEqual(quantiles["flushed_upload_bytes"]["p95"], 800_192)
        self.assertEqual(quantiles["setter_thread_alloc"]["p95"], 2)
        self.assertEqual(quantiles["encode_thread_alloc"]["p95"], 7)
        mixed = [{"A": {"quantiles": quantiles}, "B": {"quantiles": pair.validate(legacy)}}]
        self.assertIsNone(pair.paired_statistics(mixed, "A/B")["flushed_upload_bytes"])
        record["frames"][0]["parity"] = 1
        with self.assertRaisesRegex(ValueError, "incorrect frame parity"):
            pair.validate(record)
        record["frames"][0]["parity"] = 0
        record["frames"][-1].pop("flushed_buffer_writes")
        with self.assertRaisesRegex(ValueError, "inconsistent optional fields"):
            pair.validate(record)

    def test_checks_source_scene_sample_window_and_gpu_fallback(self):
        record = fixture()
        aggregates = pair.validate(record, SOURCE_A)
        self.assertIsNone(aggregates[pair.GPU_TIME])
        self.assertEqual(aggregates["encode_ns"], {"p50": 100, "p95": 100})
        with self.assertRaisesRegex(ValueError, "expected source"):
            pair.validate(record, SOURCE_B)

        mutations = (
            ("scene fingerprint", lambda run: run["scene"].update(name="different")),
            ("next_rgba8_checksum", lambda run: run.update(next_rgba8_checksum=None)),
            ("does not match raw frames", lambda run: run["frames"].pop()),
            ("out-of-order", lambda run: run["frames"][1].update(ordinal=192)),
            ("unexpected GPU time", lambda run: run["frames"][0].update(gpu_main_pass_ns=8)),
            ("summary differs from raw frames", lambda run: run["summary"]["encode_ns"].update(p95=200)),
        )
        for message, mutate in mutations:
            with self.subTest(message=message):
                invalid = fixture()
                mutate(invalid)
                with self.assertRaisesRegex(ValueError, message):
                    pair.validate(invalid)

    def test_aa_uses_absolute_paired_percentile_and_keeps_zero_base_relative_null(self):
        def run(a, b):
            return {
                "A": {"quantiles": {"metric": {"p50": a}}},
                "B": {"quantiles": {"metric": {"p50": b}}},
            }
        pairs = [run(10, 8), run(10, 13), run(0, 7)]
        metric = pair.paired_statistics(pairs, "A/A")["metric"]["p50"]
        self.assertEqual(metric["paired_b_minus_a"], [-2, 3, 7])
        self.assertEqual(metric["median_b_minus_a"], 3)
        self.assertEqual(metric["absolute_paired_difference_p90"], 7)
        self.assertEqual(metric["paired_percent_b_minus_a"], [-20, 30, None])
        self.assertEqual(metric["median_percent_b_minus_a"], 5)

    def test_local_ab_alternates_order_and_preserves_runs(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            a = executable(root / "baseline", fixture())
            b = executable(root / "candidate", fixture(80, SOURCE_B))
            output = root / "output"
            argv = ["--a", str(a), "--b", str(b), "--out", str(output), "--pairs", "2",
                    "--a-source", SOURCE_A, "--b-source", SOURCE_B, "--", "--moving-camera"]
            printed = io.StringIO()
            with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(printed):
                pair.main(argv)
            self.assertEqual(printed.getvalue().strip(), str((output / "comparison.json").resolve()))
            summary = json.loads((output / "comparison.json").read_text())
            manifest = json.loads((output / "invocation.json").read_text())
            self.assertEqual(summary["mode"], "A/B")
            self.assertEqual([row["order"] for row in summary["pairs"]], ["AB", "BA"])
            self.assertEqual(manifest["workload_arguments"], ["--moving-camera"])
            for comparison in summary["pairs"]:
                for label in "AB":
                    self.assertTrue((output / comparison[label]["record"]).is_file())
                    self.assertTrue((output / comparison[label]["stderr"]).is_file())
            metric = summary["metrics"]["encode_ns"]["p95"]
            self.assertEqual(metric["median_b_minus_a"], -20)
            self.assertEqual(metric["median_percent_b_minus_a"], -20)

    def test_alternate_pixels_mismatch_retains_evidence_without_summary(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            a = executable(root / "baseline", fixture())
            changed = fixture(100, SOURCE_B)
            changed["next_rgba8_checksum"] = "fnv1a64:3333333333333333"
            b = executable(root / "bad-pixels", changed)
            output = root / "output"
            args = ["--a", str(a), "--b", str(b), "--out", str(output), "--pairs", "1"]
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit):
                pair.main(args)
            self.assertIn("next_rgba8_checksum differs", stderr.getvalue())
            self.assertTrue((output / "001-B.json").is_file())
            self.assertFalse((output / "comparison.json").exists())


if __name__ == "__main__":
    unittest.main()
