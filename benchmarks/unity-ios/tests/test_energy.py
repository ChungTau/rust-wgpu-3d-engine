"""Offline energy tests. Every input in this module is generated fixture data."""

from __future__ import annotations

import hashlib
import io
import json
import sys
import tempfile
import unittest
import zipfile
from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import cli  # noqa: E402
import energy  # noqa: E402


def fixture(folder: Path, orders=("AB",), *, phases=True):
    artifact = folder / "synthetic.fixture"
    artifact.write_bytes(b"synthetic energy fixture\n")
    digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
    runs = []
    capture = datetime(2026, 1, 1, tzinfo=timezone.utc)
    for pair_number, order in enumerate(orders, 1):
        for position, side in enumerate(order, 1):
            run_number = len(runs) + 1
            captured = capture + timedelta(minutes=4 * run_number)
            phases_and_rates = list(zip(energy.PHASES, (2, 6, 4))) if phases else [("full", 4)]
            windows = []
            for index, (phase, rate) in enumerate(phases_and_rates):
                start = 15_000 + index * energy.WINDOW_MS
                end = start + (energy.WINDOW_MS if phases else 3 * energy.WINDOW_MS)
                middle = (start + end) // 2
                rate += 2 if side == "B" else 0
                windows.append(dict(kind=phase, start_ms=start, end_ms=end, samples=[
                    dict(start_ms=start, end_ms=middle, rate=rate - 1),
                    dict(start_ms=middle, end_ms=end, rate=rate + 1),
                ]))
            runs.append({
                "run_id": f"run-{run_number}", "engine": "rust", "build_sha256": side.lower() * 64,
                "trial": dict(pair_id=f"pair-{pair_number}", order=order, position=position, side=side),
                "controls": {
                    "device_id": "fixture-device", "os_version": "fixture-os", "scene": "S09",
                    "scene_sha256": "1" * 64, "replay_sha256": "2" * 64, "quality": "default/1x",
                    "brightness_percent": 45, "refresh_rate_hz": 60, "low_power_mode": False,
                    "posture": "portrait", "resolution_px": [1200, 800],
                    "background_activity": "quiescent", "network": "offline",
                },
                "source": {
                    "kind": "fixture", "tool_version": "fixture/v1",
                    "trace_file": artifact.name, "trace_sha256": digest, "trace_run": run_number,
                    "captured_at_utc": captured.isoformat().replace("+00:00", "Z"),
                    "exported_at_utc": "2026-01-01T01:00:00Z",
                    "capture_environment": "synthetic_fixture",
                    "clock": "trace_monotonic_ms", "channel": "whole_device",
                    "track_reference": "test whole-device track", "window_reference": "test signposts",
                    "unit": "percent_battery_energy_per_hour",
                },
                "power_states": ["battery_only"], "thermal_states": ["nominal"], "windows": windows,
            })
    return dict(schema_version=1, evidence_kind="synthetic", runs=runs)


class TestEnergy(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.manifest = self.folder / "evidence.json"

    def write(self, document):
        self.manifest.write_text(json.dumps(document), encoding="utf-8")
        return self.manifest

    def load(self, document):
        return energy.import_power_profiler(self.write(document), allow_synthetic=True)

    def cli(self, *args):
        with redirect_stdout(io.StringIO()) as stdout:
            code = cli.main(["energy", *args])
        return code, json.loads(stdout.getvalue())

    def test_legacy_blocked_and_no_output_files(self):
        with mock.patch.object(cli, "OUT_ROOT", self.folder):
            code, report = self.cli()
        self.assertEqual((code, report["status"]), (3, "BLOCKED"))
        self.assertIn("paired Unity U0", report["reason"])
        self.assertEqual(list(self.folder.iterdir()), [])

    def test_cli_explicit_fixture_opt_in_and_reproducible_provenance(self):
        path = str(self.write(fixture(self.folder)))
        args = ("--import-power-profiler", path)
        self.assertEqual(self.cli("--allow-synthetic")[0], 2)
        code, invalid = self.cli(*args)
        self.assertEqual((code, invalid["status"]), (2, "INVALID"))
        code, report = self.cli(*args, "--allow-synthetic")
        self.assertEqual((code, report["status"], report["evidence_kind"]), (0, "SYNTHETIC", "synthetic"))
        self.assertEqual(report["provenance"], "synthetic_fixture")
        self.assertEqual(report["manifest_sha256"], hashlib.sha256(self.manifest.read_bytes()).hexdigest())
        self.assertEqual(self.cli(*args, "--allow-synthetic"), (0, report))
        self.assertEqual(sorted(item.name for item in self.folder.iterdir()), ["evidence.json", "synthetic.fixture"])

    def test_matches_recorded_pairs_and_integrates_interval_means(self):
        for orders in (("AB", "BA", "AB"), ("BA", "AB", "BA")):
            with self.subTest(orders=orders):
                document = fixture(self.folder, orders)
                document["runs"].reverse()
                report = self.load(document)
                self.assertEqual([pair["order"] for pair in report["pairs"]], list(orders))
                first = report["pairs"][0]
                expected_first_a = "run-1" if orders[0] == "AB" else "run-2"
                self.assertEqual(first["a_run_id"], expected_first_a)
                self.assertAlmostEqual(first["delta_b_minus_a_battery_energy_percentage_points"], 0.1)
                for delta in first["window_deltas_b_minus_a_battery_energy_percentage_points"].values():
                    self.assertAlmostEqual(delta, 2 / 60)
                self.assertEqual(report["runs"][0]["windows"][0]["start_ms"], 15_000)

    def test_full_window_allows_actual_zero_for_known_battery_supply(self):
        document = fixture(self.folder, phases=False)
        for sample in document["runs"][0]["windows"][0]["samples"]:
            sample["rate"] = 0
        report = self.load(document)
        self.assertEqual(report["runs"][0]["battery_energy_percent"], 0)
        self.assertAlmostEqual(report["pairs"][0]["delta_b_minus_a_battery_energy_percentage_points"], 0.3)
        self.assertEqual([window["kind"] for window in report["runs"][0]["windows"]], ["full"])

    def test_missing_samples_and_unknown_state_are_not_zero(self):
        for field in (None, "power_states", "thermal_states"):
            with self.subTest(field=field):
                document = fixture(self.folder)
                run = document["runs"][0]
                if field:
                    run[field] = ["unknown"]
                else:
                    run["windows"][0]["samples"][1].update(rate=None, missing_reason="Profiler export omitted interval")
                report = self.load(document)
                self.assertEqual(report["status"], "NOT_MEASURED")
                self.assertIsNone(report["runs"][0]["battery_energy_percent"])
                pair = report["pairs"][0]
                self.assertIsNone(pair["delta_b_minus_a_battery_energy_percentage_points"])
                self.assertTrue(all(value is None for value in pair["window_deltas_b_minus_a_battery_energy_percentage_points"].values()))
                if not field:
                    missing = report["runs"][0]["windows"][0]["missing_samples"]
                    self.assertEqual(missing, [{"sample_index": 1, "reason": "Profiler export omitted interval"}])
                code, _ = self.cli("--import-power-profiler", str(self.manifest), "--allow-synthetic")
                self.assertEqual(code, 3)

    def test_charging_and_thermal_drift_are_ineligible(self):
        for field, states in (("power_states", ["battery_only", "wired"]),
                              ("power_states", ["magsafe"]), ("thermal_states", ["nominal", "fair", "nominal"])):
            with self.subTest(states=states):
                document = fixture(self.folder)
                document["runs"][0][field] = states
                report = self.load(document)
                self.assertEqual(report["status"], "INELIGIBLE")
                run = report["runs"][0]
                self.assertEqual(run[field], states)
                for window in run["windows"]:
                    self.assertEqual(window["status"], "INELIGIBLE")
                    self.assertIsNone(window["battery_energy_percent"])
                self.assertIsNone(report["pairs"][0]["delta_b_minus_a_battery_energy_percentage_points"])

    def test_invalid_and_incompatible_evidence(self):
        for label, mutate, expected_message in (
            ("mixed engine", lambda runs: runs[1].update(engine="unity"), "same engine"),
            ("changed controls", lambda runs: runs[1]["controls"].update(brightness_percent=70), "controls"),
            ("changed scene", lambda runs: runs[1]["controls"].update(scene_sha256="3" * 64), "workload"),
            ("different start state", lambda runs: runs[1].update(thermal_states=["fair"]), "starting thermal states"),
            ("same build", lambda runs: runs[1].update(build_sha256=runs[0]["build_sha256"]), "distinct builds"),
            ("bad pair", lambda runs: runs[1]["trial"].update(pair_id="different"), "pair_id"),
            ("incompatible order", lambda runs: runs[1]["trial"].update(order="BA"), "position"),
            ("unbalanced orders", lambda runs: [r["trial"].update(order="AB", side="AB"[i]) for i, r in enumerate(runs[2:])], "alternate"),
            ("build drift", lambda runs: runs[-1].update(build_sha256="c" * 64), "fixed for each side"),
            ("duplicate run", lambda runs: runs[1].update(run_id=runs[0]["run_id"]), "run IDs"),
            ("duplicate trace run", lambda runs: runs[1]["source"].update(trace_run=1), "source trace run"),
            ("overlapping runs", lambda runs: runs[1]["source"].update(captured_at_utc=runs[0]["source"]["captured_at_utc"]), "overlap"),
            ("bad digest", lambda runs: runs[1]["source"].update(trace_sha256="0" * 64), "SHA-256 mismatch"),
            ("unknown clock", lambda runs: runs[1]["source"].update(clock="wall_clock"), "source.clock"),
            ("ambiguous timestamp", lambda runs: runs[1]["source"].update(captured_at_utc="2026-01-01T00:08:00"), "UTC"),
            ("unknown unit", lambda runs: runs[1]["source"].update(unit="mWh"), "source.unit"),
            ("app impact", lambda runs: runs[1]["source"].update(channel="app_power_impact"), "source.channel"),
            ("simulator source", lambda runs: runs[1]["source"].update(capture_environment="simulator"), "capture_environment"),
            ("missing power state", lambda runs: runs[1].pop("power_states"), "missing power_states"),
            ("bad window", lambda runs: runs[1]["windows"][0].update(end_ms=74_999), "protocol durations"),
            ("disconnected windows", lambda runs: runs[1]["windows"][1].update(start_ms=75_001, end_ms=135_001), "contiguous"),
            ("sample gap", lambda runs: runs[1]["windows"][0]["samples"][1].update(start_ms=45_001), "gaps or overlaps"),
            ("sample overlap", lambda runs: runs[1]["windows"][0]["samples"][1].update(start_ms=44_999), "gaps or overlaps"),
            ("incomplete coverage", lambda runs: runs[1]["windows"][0]["samples"][1].update(end_ms=74_999), "cover the end"),
            ("negative rate", lambda runs: runs[1]["windows"][0]["samples"][0].update(rate=-1), "sample.rate"),
            ("non-finite rate", lambda runs: runs[1]["windows"][0]["samples"][0].update(rate=float("inf")), "sample.rate"),
            ("missing reason", lambda runs: runs[1]["windows"][0]["samples"][0].update(rate=None), "missing missing_reason"),
            ("trace traversal", lambda runs: runs[1]["source"].update(trace_file="../synthetic.fixture"), "sibling"),
        ):
            with self.subTest(label=label):
                document = fixture(self.folder, ("AB", "BA") if label in {"unbalanced orders", "build drift"} else ("AB",))
                mutate(document["runs"])
                with self.assertRaisesRegex(energy.EvidenceError, expected_message):
                    self.load(document)

    def test_rejects_duplicate_json_keys_and_bounded_local_files(self):
        self.manifest.write_text('{"schema_version":1,"schema_version":1}', encoding="utf-8")
        with self.assertRaisesRegex(energy.EvidenceError, "duplicate JSON key"):
            energy.import_power_profiler(self.manifest)
        with mock.patch.object(energy, "MAX_MANIFEST_BYTES", 3):
            with self.assertRaisesRegex(energy.EvidenceError, "exceeds 3 bytes"):
                energy.import_power_profiler(self.manifest)
        document = fixture(self.folder)
        with mock.patch.object(energy, "MAX_TRACE_BYTES", 10):
            with self.assertRaisesRegex(energy.EvidenceError, "exceeds 10 bytes"):
                self.load(document)
        self.manifest.unlink()
        self.manifest.mkdir()
        with self.assertRaises(energy.EvidenceError):
            energy.import_power_profiler(self.manifest)

    def test_manual_import_rejects_fixture_relabeling_and_identifies_operator_provenance(self):
        document = fixture(self.folder)
        document["evidence_kind"] = "manual_power_profiler"
        with self.assertRaisesRegex(energy.EvidenceError, "source.kind"):
            self.load(document)
        source_artifact = self.folder / "parser-test.trace.zip"
        source_artifact.write_bytes(b"not an archive")
        for run in document["runs"]:
            run["source"].update(kind="power_profiler", capture_environment="offline_ios_device",
                                 trace_file=source_artifact.name)
        with self.assertRaisesRegex(energy.EvidenceError, "ZIP archive"):
            self.load(document)
        # This tests only the operator-declared import path. The ZIP is fabricated.
        with zipfile.ZipFile(source_artifact, "w") as archive:
            archive.writestr("parser-test.trace/fixture", b"not a physical recording")
        for run in document["runs"]:
            run["source"]["trace_sha256"] = hashlib.sha256(source_artifact.read_bytes()).hexdigest()
        code, report = self.cli("--import-power-profiler", str(self.write(document)))
        self.assertEqual((code, report["status"]), (0, "IMPORTED"))
        self.assertEqual(report["provenance"], "operator_declared_capture")


if __name__ == "__main__":
    unittest.main()
