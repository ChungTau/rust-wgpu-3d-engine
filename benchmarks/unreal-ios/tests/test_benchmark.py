"""Offline fixture and evidence regression tests, with synthetic records only."""

import copy
from datetime import datetime, timedelta, timezone
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
SUITE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SUITE_DIR))

import evidence
import scenes
from image_compare import encode_png_rgba

WHEN = datetime(2026, 12, 1, tzinfo=timezone.utc)


def iso(value):
    return value.isoformat().replace("+00:00", "Z")


def evidence_file(path, content):
    path.write_bytes(content)
    return {"file": path.name, "sha256": scenes.digest(path)}


def samples_document(run_id, trace_sha, *, fps=60, gpu=3.0):
    return {
        "schema": evidence.SAMPLE_SCHEMA, "trace_sha256": trace_sha, "trace_run": 1, "run_id": run_id,
        "method": evidence.OPERATOR_METHOD,
        "frames": [[2.0, gpu, 1000.0 / fps]] * (10 * fps),
        "phys_footprint_bytes": [200_000_000] * 10,
    }


class DeadlineAccounting(unittest.TestCase):
    def metrics(self, fps, intervals):
        sha = "a" * 64
        samples = samples_document("x", sha, fps=fps)
        samples["frames"] = [[2.0, 3.0, dt] for dt in intervals]
        return evidence.sample_metrics(samples, 10, fps, sha)

    def test_full_cadence_and_allowed_extra_intervals(self):
        for fps in (30, 60):
            for surplus in (0, 3):
                with self.subTest(fps=fps, surplus=surplus):
                    count = 10 * fps + surplus
                    metrics = self.metrics(fps, [10_000 / count] * count)
                    self.assertEqual(metrics["expected_intervals"], count)
                    self.assertEqual(metrics["missed_deadlines"], 0)
                    self.assertEqual(metrics["missed_rate"], 0.0)

    def test_counts_shortfall_missed_by_individual_intervals(self):
        cases = [
            (30, [1000 / 12] * 3 + [1000 / 60] + [1000 / 30] * 292, 4),
            (60, [10_000 / 588] * 588, 12),
        ]
        for fps, intervals, misses in cases:
            with self.subTest(fps=fps):
                metrics = self.metrics(fps, intervals)
                self.assertEqual(metrics["frames"], len(intervals))
                self.assertEqual(metrics["missed_deadlines"], misses)
                self.assertEqual(metrics["missed_rate"], misses / (10 * fps))

    def test_preserves_interval_misses_and_does_not_double_count_a_stall(self):
        budget = 1000 / 30
        for intervals in ([500.0] + [budget] * 285, [budget] * 285 + [500.0]):
            metrics = self.metrics(30, intervals)
            self.assertEqual(metrics["missed_deadlines"], 14)

        metrics = self.metrics(30, [budget + 2] * 4 + [budget - 8 / 296] * 296)
        self.assertEqual(metrics["frames"], 300)
        self.assertEqual(metrics["missed_deadlines"], 4)

    def test_exact_pacing_limit_and_first_count_above_limit(self):
        images = {"CP01": {"status": "PASS"}}
        for fps, limit in ((30, 3), (60, 6)):
            expected = 10 * fps
            full = {"metrics": self.metrics(fps, [1000 / fps] * expected)}
            for misses, decision in ((limit, "PARITY"), (limit + 1, "MISS_GATE_FAILED")):
                with self.subTest(fps=fps, misses=misses):
                    count = expected - misses
                    measured = {"metrics": self.metrics(fps, [10_000 / count] * count)}
                    pairs = [(order, full, measured) for order in ("AB", "BA") * 5]
                    self.assertEqual(measured["metrics"]["missed_rate"], misses / expected)
                    self.assertEqual(evidence.decide(pairs, evidence.pair_statistics(pairs), images), decision)

    def test_window_coverage_accepts_exactly_50_ms_on_either_side(self):
        for window_ms, expected in ((9950, 597), (10_050, 603)):
            with self.subTest(window_ms=window_ms):
                metrics = self.metrics(60, [window_ms / expected] * expected)
                self.assertEqual(metrics["timed_seconds"], window_ms / 1000)
                self.assertEqual(metrics["expected_intervals"], expected)
        for window_ms in (9949.99, 10_050.01):
            with self.subTest(window_ms=window_ms):
                with self.assertRaisesRegex(ValueError, "do not cover the timed window"):
                    self.metrics(60, [window_ms / 600] * 600)

    def test_pacing_limit_uses_the_covered_window(self):
        for window_ms, expected, at_most_one_percent in ((9950, 597, 5), (10_050, 603, 6)):
            for misses in (at_most_one_percent, at_most_one_percent + 1):
                with self.subTest(window_ms=window_ms, misses=misses):
                    count = expected - misses
                    metrics = self.metrics(60, [window_ms / count] * count)
                    self.assertEqual(metrics["expected_intervals"], expected)
                    self.assertEqual(metrics["missed_deadlines"], misses)
                    self.assertEqual(metrics["missed_rate"] <= evidence.MAX_MISS_RATE, misses == at_most_one_percent)


class Benchmark(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = TemporaryDirectory()
        cls.addClassCleanup(cls.directory.cleanup)
        cls.packs = Path(cls.directory.name) / "packs"
        cls.index = scenes.generate(cls.packs)

    def setUp(self):
        directory = TemporaryDirectory(dir=self.directory.name)
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def headers(self, *, battery=False, fps=60):
        entry, manifest = scenes.validate(self.packs, ("U01", "default"))
        doc = {
            "schema": evidence.BATTERY_SCHEMA if battery else evidence.SCHEMA,
            "evidence_kind": "synthetic", "target_fps": fps,
            "profile": "deferred", "scene": "U01", "density": "default",
            "manifest_sha256": entry["manifest_sha256"], "replay_sha256": entry["replay_sha256"],
            "device": {"model": "iPhone 18 Pro", "device_id": "test-device", "os_version": "test-os"},
            "builds": {
                "unreal": {"configuration": "Shipping", "renderer": "deferred", "source_revision": "a" * 40,
                           "engine_version": "fixture", "artifact": evidence_file(self.root / "ue.ipa", b"UE fixture")},
                "rust": {"configuration": "Release", "renderer": "wgpu_metal", "source_revision": "b" * 40,
                         "engine_version": "fixture", "artifact": evidence_file(self.root / "rust.ipa", b"Rust fixture")},
            },
            "runs": [],
        }
        return doc, manifest

    def image(self, engine, pixel):
        png = self.root / f"{engine}-CP01.png"
        encode_png_rgba(png, 32, 32, bytes(pixel) * 32 * 32)
        return {"file": png.name, "sha256": scenes.digest(png)}

    def performance_document(self, *, fps=60):
        doc, manifest = self.headers(fps=fps)
        settings = {}
        doc["captures"] = {}
        for engine, build in doc["builds"].items():
            effective = evidence.effective_profile("deferred", manifest, fps, engine)
            effective.update(render_px=[32, 32], output_px=[32, 32])
            settings[engine] = effective
            doc["captures"][engine] = {
                "build_sha256": build["artifact"]["sha256"], "manifest_sha256": doc["manifest_sha256"],
                "replay_sha256": doc["replay_sha256"], "device": doc["device"], "captured_at_utc": iso(WHEN),
                "effective": effective, "kind": "resolved_drawable_srgb8",
                "images": {"CP01": self.image(engine, (59, 62, 72, 255))},
            }
        for index, order in enumerate(("AB", "BA", "AB")):
            for position, side in enumerate(order, 1):
                engine = evidence.SIDES[side]
                name = f"pair{index}-{side}"
                trace = evidence_file(self.root / f"{name}.fixture", name.encode())
                data = samples_document(name, trace["sha256"], fps=fps)
                file = self.root / f"{name}.json"
                scenes.json_write(file, data)
                doc["runs"].append({
                    "run_id": name, "launch_id": f"launch-{name}", "session_id": f"session-{index}",
                    "engine": engine, "build_sha256": doc["builds"][engine]["artifact"]["sha256"],
                    "manifest_sha256": doc["manifest_sha256"], "replay_sha256": doc["replay_sha256"],
                    "device": doc["device"], "effective": settings[engine], "warmup_s": 10.0, "timed_s": 10.0,
                    "started_at_utc": iso(WHEN + timedelta(minutes=2 * index + position)),
                    "trial": {"pair_id": str(index), "position": position, "order": order, "side": side},
                    "controls": {"brightness_percent": 50, "refresh_rate_hz": 60, "low_power_mode": False,
                                 "power": "battery_only", "thermal_states": ["nominal"],
                                 "posture": "portrait jig", "background_activity": "quiet", "network": "offline"},
                    "trace": trace, "trace_run": 1,
                    "samples": {"file": file.name, "sha256": scenes.digest(file)},
                })
        return doc, settings

    def battery_document(self):
        doc, _ = self.headers(battery=True, fps=30)
        for index, side in enumerate("AB"):
            engine = evidence.SIDES[side]
            trace = evidence_file(self.root / f"{side}.fixture", b"energy " + side.encode())
            captured = WHEN + timedelta(minutes=index * 5)
            doc["runs"].append({
                "run_id": side, "engine": engine, "build_sha256": doc["builds"][engine]["artifact"]["sha256"],
                "trial": {"pair_id": "1", "position": index + 1, "order": "AB", "side": side},
                "controls": {"device_id": "test-device", "os_version": "test-os", "scene": "U01/default",
                             "scene_sha256": doc["manifest_sha256"], "replay_sha256": doc["replay_sha256"],
                             "quality": "m0_fixed_v1/deferred/none1@30", "brightness_percent": 50,
                             "refresh_rate_hz": 60, "low_power_mode": False, "posture": "portrait jig",
                             "resolution_px": [1206, 2622], "background_activity": "quiet", "network": "offline"},
                "power_states": ["battery_only"], "thermal_states": ["nominal"],
                "source": {"kind": "fixture", "tool_version": "fixture", "trace_file": trace["file"],
                           "trace_sha256": trace["sha256"], "trace_run": 1, "captured_at_utc": iso(captured),
                           "exported_at_utc": iso(captured + timedelta(minutes=4)),
                           "capture_environment": "synthetic_fixture", "clock": evidence.energy.CLOCK,
                           "channel": "whole_device", "unit": evidence.energy.UNIT,
                           "track_reference": "whole device", "window_reference": "protocol window"},
                "windows": [{"kind": "full", "start_ms": 0, "end_ms": 180_000,
                             "samples": [{"start_ms": 0, "end_ms": 180_000, "rate": 10.0}]}],
            })
        return doc

    def test_fixed_matrix_and_determinism(self):
        self.assertEqual(scenes.validate(self.packs), 15)
        self.assertEqual(scenes.generate(self.root / "regenerated"), self.index)
        _, dense = scenes.validate(self.packs, ("U03", "dense"))
        self.assertGreater(dense["visibility_expectations"]["total_instances"], 2_500)
        for density in ("1000", "10000", "100000"):
            _, inst = scenes.validate(self.packs, ("U02", density))
            self.assertEqual(inst["instances"][0]["count"], int(density))
        _, lights = scenes.validate(self.packs, ("U06", "256"))
        self.assertEqual(len(lights["lighting"]["local_lights"]), 256)
        _, pbr = scenes.validate(self.packs, ("U08", "default"))
        self.assertEqual(pbr["textures"][0]["width"], 2048)
        _, cut = scenes.validate(self.packs, ("U09", "1x"))
        self.assertEqual(cut["unreal_ios"]["camera_cuts_s"], [22.0])
        _, sustained = scenes.validate(self.packs, ("U10", "1x"))
        self.assertEqual(sustained["render_config"]["duration_s"], 600.0)
        self.assertEqual(sustained["camera_path"]["loop_duration_s"], 60.0)

    def test_replay_identity_includes_interpolation_and_quarter_samples(self):
        entry, manifest = scenes.validate(self.packs, ("U09", "1x"))
        first, second, before, after, *_ = manifest["camera_path"]["keyframes"]
        t = (3.0 - first["t"]) / (second["t"] - first["t"])
        self.assertEqual(t, 0.25)
        for key, expected in (("eye", [0, 3.1, 34.5]), ("target", [0, 3.75, -4.5])):
            for a, b, value in zip(first[key], second[key], expected):
                self.assertAlmostEqual(a + (b - a) * t, value)
        self.assertEqual((before["t"], before["eye"]), (18.0, [15, 14, 32]))
        self.assertEqual((after["t"], after["eye"]), (22.0, [-21, 18, -28]))
        manifest["unreal_ios"]["camera_policy"] = "smoothstep"
        self.assertNotEqual(scenes.replay_hash(manifest), entry["replay_sha256"])

    def test_self_consistently_rehashed_pack_is_not_the_fixture(self):
        packs = self.root / "packs"
        dest = packs / "U01/default"
        dest.mkdir(parents=True)
        manifest = scenes.json_read(self.packs / "U01/default/manifest.json")
        manifest["lighting"]["directional"]["intensity"] = 313.0
        scenes.shared._finalize_manifest(dest, manifest)
        index = copy.deepcopy(self.index)
        index["scenes"][0]["manifest_sha256"] = scenes.digest(dest / "manifest.json")
        scenes.json_write(packs / "index.json", index)
        with self.assertRaisesRegex(ValueError, "fixed offline fixture"):
            scenes.validate(packs, ("U01", "default"))

    def test_performance_synthetic_is_explicit_and_no_claim(self):
        doc, settings = self.performance_document(fps=30)
        path = self.root / "comparison.json"
        scenes.json_write(path, doc)
        with self.assertRaisesRegex(ValueError, "allow-synthetic"):
            evidence.compare(path, self.packs)
        with patch.object(evidence, "effective_profile", side_effect=lambda profile, manifest, fps, engine: settings[engine]):
            result = evidence.compare(path, self.packs, allow_synthetic=True)
        self.assertEqual(result["status"], "SYNTHETIC")
        self.assertEqual(result["qualification"], {
            "scope": "single_workload",
            "workload_status": "NOT_EVALUATED",
            "workload_improvement_metric": None,
            "engine_claim_eligible": False,
            "engine_wide": {"performance": "NOT_EVALUATED", "energy": "NOT_EVALUATED", "startup": "NOT_EVALUATED"},
        })
        self.assertEqual(result["independent_pairs"], 3)
        self.assertEqual(result["checkpoints"]["CP01"]["status"], "PASS")
        self.assertEqual(result["runs"][0]["metrics"]["expected_intervals"], 300)
        self.assertIn("present_interval_p99_ms", result["metrics"])
        self.assertEqual(result["battery_status"], "NOT_MEASURED")

    def test_match_quality_and_capture(self):
        doc, settings = self.performance_document()
        path = self.root / "comparison.json"
        doc["captures"]["unreal"]["images"]["CP01"] = self.image("unreal", (0, 0, 0, 255))
        scenes.json_write(path, doc)
        with patch.object(evidence, "effective_profile", side_effect=lambda profile, manifest, fps, engine: settings[engine]):
            result = evidence.compare(path, self.packs, allow_synthetic=True)
            self.assertEqual(result["checkpoints"]["CP01"]["status"], "FAIL")
            doc["runs"][0]["effective"] = {**settings["unreal"], "msaa_samples": 4}
            scenes.json_write(path, doc)
            with self.assertRaisesRegex(ValueError, "active features"):
                evidence.compare(path, self.packs, allow_synthetic=True)

    def test_declared_simulator_and_missing_trace_are_rejected(self):
        doc, settings = self.performance_document()
        path = self.root / "comparison.json"
        doc["device"]["device_id"] = "simulator"
        scenes.json_write(path, doc)
        with self.assertRaisesRegex(ValueError, "Unknown device device_id"):
            evidence.compare(path, self.packs, allow_synthetic=True)

        doc["device"]["device_id"] = "test-device"
        missing_trace = doc["runs"][0]["trace"]["file"]
        (self.root / missing_trace).unlink()
        scenes.json_write(path, doc)
        with patch.object(evidence, "effective_profile", side_effect=lambda profile, manifest, fps, engine: settings[engine]):
            with self.assertRaisesRegex(ValueError, "Missing or invalid artifact"):
                evidence.compare(path, self.packs, allow_synthetic=True)

    def test_reject_duplicate_launch_and_trace(self):
        doc, settings = self.performance_document()
        path = self.root / "comparison.json"
        doc["runs"][1]["launch_id"] = doc["runs"][0]["launch_id"]
        scenes.json_write(path, doc)
        with patch.object(evidence, "effective_profile", side_effect=lambda profile, manifest, fps, engine: settings[engine]):
            with self.assertRaisesRegex(ValueError, "launch was reused"):
                evidence.compare(path, self.packs, allow_synthetic=True)
        trial = {"pair_id": "x", "order": "AB", "position": 1, "side": "A"}
        runs = [({"run_id": "a", "trial": trial}, WHEN, WHEN, ("trace", 3)),
                ({"run_id": "b", "trial": dict(trial, side="B", position=2)}, WHEN, WHEN, ("trace", 3))]
        with self.assertRaisesRegex(ValueError, "trace run was reused"):
            evidence.paired_order(runs)

    def test_exact_cadence_rejects_oversampling(self):
        sha = "a" * 64
        with self.assertRaisesRegex(ValueError, "oversampled"):
            evidence.sample_metrics(samples_document("x", sha), 10, 30, sha)

    def test_decisions_with_paired_uncertainty(self):
        images = {"CP01": {"status": "PASS"}}
        full = evidence.sample_metrics(samples_document("x", "a" * 64), 10, 60, "a" * 64)
        baseline = {"metrics": full}
        pairs = [("AB" if index % 2 else "BA", baseline, baseline) for index in range(10)]
        intervals = evidence.pair_statistics(pairs)
        self.assertEqual(evidence.decide(pairs, intervals, images), "PARITY")
        self.assertEqual(evidence.decide(pairs[:3], intervals, images), "PROVISIONAL")
        self.assertEqual(evidence.decide(pairs, intervals, {}), "IMAGE_GATE_FAILED")
        sample = {"metrics": copy.deepcopy(full)}
        sample["metrics"]["gpu_ms"]["p95"] = 2.7
        improved = [(order, a, sample) for order, a, _ in pairs]
        self.assertEqual(evidence.decide(improved, evidence.pair_statistics(improved), images), "IMPROVEMENT")
        sample["metrics"]["gpu_ms"]["p95"] = 4.0
        self.assertEqual(evidence.decide(improved, evidence.pair_statistics(improved), images), "REGRESSION")
        conflicting = [(order, a, sample if order == "AB" else a) for order, a, _ in pairs]
        self.assertEqual(evidence.decide(conflicting, evidence.pair_statistics(conflicting), images), "INCONCLUSIVE")
        sample["metrics"]["missed_rate"] = 0.02
        self.assertEqual(evidence.decide(improved, intervals, images), "MISS_GATE_FAILED")
        self.assertEqual(evidence.decide([(order, sample, sample) for order, _, _ in pairs], intervals, images),
                         "BOTH_MISS_GATE_FAILED")

    def test_local_parity_and_gpu_improvement_have_no_engine_wide_claim(self):
        for status, metric in (("PARITY", None), ("IMPROVEMENT", "gpu_ms.p95")):
            with self.subTest(status=status):
                self.assertEqual(evidence.qualification(status), {
                    "scope": "single_workload",
                    "workload_status": status,
                    "workload_improvement_metric": metric,
                    "engine_claim_eligible": False,
                    "engine_wide": {"performance": "NOT_EVALUATED", "energy": "NOT_EVALUATED", "startup": "NOT_EVALUATED"},
                })

    def test_battery_reuses_importer_without_synthetic_delta(self):
        doc = self.battery_document()
        path = self.root / "battery.json"
        scenes.json_write(path, doc)
        result = evidence.compare_battery(path, self.packs, allow_synthetic=True)
        self.assertEqual(result["status"], "SYNTHETIC")
        self.assertEqual(result["qualification"]["scope"], "single_workload")
        self.assertEqual(result["qualification"]["workload_status"], "NOT_EVALUATED")
        self.assertEqual(result["qualification"]["engine_wide"]["energy"], "NOT_EVALUATED")
        self.assertIsNone(result["pairs"][0]["total_delta_percentage_points"])
        self.assertEqual([run["engine"] for run in result["runs"]], ["unreal", "rust"])
        with self.assertRaisesRegex(ValueError, "allow-synthetic"):
            evidence.compare_battery(path, self.packs)
        (self.root / "A.fixture").write_bytes(b"incorrect hash")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            evidence.compare_battery(path, self.packs, allow_synthetic=True)

    def test_cli_rejects_broken_pack(self):
        broken = subprocess.run([SUITE_DIR / "benchmark", "validate", "--packs", self.root],
                                text=True, capture_output=True, check=False)
        self.assertEqual(broken.returncode, 2)
        self.assertIn("INVALID", broken.stderr)


if __name__ == "__main__":
    unittest.main()
