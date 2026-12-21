from contextlib import contextmanager, redirect_stderr, redirect_stdout
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import io
import json
from pathlib import Path
import plistlib
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from test_device import ENTRY, MANIFEST, RUN, RUST_RUN, SESSION, UDID, device, valid_rust, valid_ue


footprint = device.footprint
DURATION = 3
RUST_REPLAY = "22222222-1234-1234-1234-123456789abc"
UE_REPLAY = "E" * 32


def footprint_report(engine, duration=DURATION):
    offset = 0.010 if engine == "rust" else 0.090
    phase = 0.001 if engine == "rust" else 0.004
    samples = []
    for slot in range(duration):
        trigger = slot + offset if slot else 0
        samples.append({"slot": slot, "trigger_elapsed_s": trigger,
                        "read_start_s": trigger + phase, "read_end_s": trigger + phase + 0.001,
                        "bytes": 10_000 + slot * 2_000, "reason": None})
    return {"process_footprint": {"schema": footprint.SCHEMA, "source": "task_vm_info.phys_footprint",
                                  "unit": "bytes", "clock": footprint.CLOCKS[engine],
                                  "schedule": "first_tick_per_second", "duration_s": duration,
                                  "observed_duration_s": duration + 0.013, "samples": samples},
            **({"observed_measure_s": duration + 0.013} if engine == "rust" else {})}


class FootprintWireTest(unittest.TestCase):
    def test_both_wires_return_actual_sample_offsets_and_skew(self):
        rust, unreal = (footprint_report(engine) for engine in ("rust", "unreal"))
        for engine, report in (("rust", rust), ("unreal", unreal)):
            result = footprint.summarize(report, engine, float(DURATION))
            self.assertEqual(result["status"], "AVAILABLE")
            self.assertEqual(result["success_count"], DURATION)
            self.assertEqual(result["sampled_peak_bytes"], 14_000)
            self.assertAlmostEqual(result["max_read_latency_ms"], 1)
        rust_summary = footprint.summarize(rust, "rust", DURATION)
        self.assertAlmostEqual(rust_summary["max_adjacent_read_start_gap_ms"], 1010)
        self.assertAlmostEqual(rust_summary["max_trigger_to_read_start_ms"], 1)
        self.assertAlmostEqual(rust_summary["max_read_start_offset_ms"], 11)
        self.assertAlmostEqual(footprint.pair_skew(rust, unreal)["max_same_slot_read_start_skew_ms"], 83)

    def test_excluded_end_boundary_is_inclusive_and_independent_of_wall_interval(self):
        for observed, status in ((3, "AVAILABLE"), (3.05, "AVAILABLE"), (3.050000001, "UNAVAILABLE"),
                                 (2.999999999, "UNAVAILABLE"), (None, "UNAVAILABLE")):
            with self.subTest(observed=observed):
                report = footprint_report("unreal")
                report["wall_interval_s"] = 3.009
                report["process_footprint"]["observed_duration_s"] = observed
                self.assertEqual(footprint.summarize(report, "unreal", DURATION)["status"], status)

    def test_rust_end_must_match_existing_measured_boundary(self):
        report = footprint_report("rust")
        report["observed_measure_s"] = DURATION + 0.025
        with self.assertRaisesRegex(ValueError, "boundaries differ"):
            footprint.summarize(report, "rust", DURATION)

    def test_wire_fields_and_types_are_strict(self):
        for key, value in (("schema", "w3d-unreal-ios/footprint/0"), ("unit", "MiB"),
                           ("schedule", "preprogrammed_timer"), ("source", "rss"),
                           ("clock", "CACurrentMediaTime"), ("bogus", True),
                           ("duration_s", float(DURATION)), ("duration_s", True),
                           ("observed_duration_s", float("nan")), ("observed_duration_s", float("inf")),
                           ("observed_duration_s", 10**500), ("observed_duration_s", True)):
            with self.subTest(key=key, value=value):
                report = footprint_report("unreal")
                report["process_footprint"][key] = value
                with self.assertRaises(ValueError):
                    footprint.summarize(report, "unreal", DURATION)
        with self.assertRaisesRegex(ValueError, "lacks"):
            footprint.summarize({"process_footprint_samples": [123]}, "rust", DURATION)

    def test_manifest_duration_must_be_whole_and_bounded(self):
        for value in (True, "30", -1, 0, 600.5, 601, 3.01, float("inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                footprint.duration_seconds(value)
        self.assertEqual(footprint.duration_seconds(600.0), 600)

    def test_forged_coverage_and_invalid_values_fail(self):
        for key, value in (("slot", 0), ("slot", True), ("slot", 2), ("bytes", True), ("bytes", 0),
                           ("bytes", 1.0), ("bytes", footprint.MAX_BYTES + 1), ("bytes", None),
                           ("read_end_s", 2.0), ("read_start_s", 1.0), ("trigger_elapsed_s", float("inf")),
                           ("read_end_s", float("nan")), ("trigger_elapsed_s", None), ("read_end_s", True),
                           ("extra_key", "unexpected")):
            with self.subTest(key=key, value=value):
                report = footprint_report("unreal")
                report["process_footprint"]["samples"][1][key] = value
                with self.assertRaisesRegex(ValueError, "[Ff]ootprint slot 1"):
                    footprint.summarize(report, "unreal", DURATION)
        report = footprint_report("unreal")
        samples = report["process_footprint"]["samples"]
        samples.pop(1)
        with self.assertRaisesRegex(ValueError, "slot count"):
            footprint.summarize(report, "unreal", DURATION)
        report = footprint_report("unreal")
        report["process_footprint"]["samples"][0]["trigger_elapsed_s"] = 0.001
        with self.assertRaisesRegex(ValueError, "slot 0"):
            footprint.summarize(report, "unreal", DURATION)

    def test_well_formed_failures_are_unavailable_without_backfill_or_peak(self):
        for reason in sorted(footprint.REASONS):
            with self.subTest(reason=reason):
                report = footprint_report("unreal")
                sample = report["process_footprint"]["samples"][1]
                sample.update(bytes=None, reason=reason)
                if reason in ("missing_tick", "invalid_clock", "unavailable"):
                    sample.update(trigger_elapsed_s=None, read_start_s=None, read_end_s=None)
                elif reason == "crossed_boundary":
                    sample["read_end_s"] = 2
                result = footprint.summarize(report, "unreal", DURATION)
                self.assertEqual(result["status"], "UNAVAILABLE")
                self.assertEqual(result["success_count"], 2)
                self.assertEqual(result["failure_counts"], {reason: 1})
                self.assertNotIn("sampled_peak_bytes", result)

    def test_failure_reason_cannot_contradict_slot_data(self):
        for failure in ({"reason": "missing_tick", "bytes": None}, {"reason": "invalid_clock"},
                        {"reason": "crossed_boundary", "bytes": None}, {"reason": "typo", "bytes": None},
                        {"reason": [], "bytes": None},
                        {"reason": "query_failed", "bytes": None, "read_end_s": None}):
            with self.subTest(failure=failure):
                report = footprint_report("unreal")
                report["process_footprint"]["samples"][1].update(failure)
                with self.assertRaisesRegex(ValueError, "Footprint slot 1"):
                    footprint.summarize(report, "unreal", DURATION)


class FootprintHarnessTest(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.out = Path(scratch.name)
        self.start = datetime(2025, 1, 1, tzinfo=timezone.utc)
        self.end = self.start + timedelta(minutes=45)
        self.args = SimpleNamespace(out=self.out, profile="forward", fps=60, run=1, footprint=True)
        self.manifest = deepcopy(MANIFEST)
        self.manifest["render_config"].update(reference_width_px=16, reference_height_px=16, duration_s=3.0)
        self.pack = ENTRY, self.manifest
        size = patch.object(device, "SIZE", [16, 16])
        size.start()
        self.addCleanup(size.stop)
        device.write_json(self.out / "device-session.json", {"device_udid": UDID, **ENTRY,
                          "started_utc": self.start.isoformat(), "deadline_utc": self.end.isoformat()})
        self.installs = {target: self.prepare_install(target) for target in ("rust", "forward")}
        self.add_checkpoint_set()
        with redirect_stdout(io.StringIO()):
            self.assertEqual(device.gate(SimpleNamespace(out=self.out, profile="forward", checkpoint="all", fps=60),
                                         self.pack), 0)

    def prepare_install(self, target):
        app = self.out / f"{target}.app"
        signature = app / "_CodeSignature/CodeResources"
        signature.parent.mkdir(parents=True)
        signature.write_bytes(f"{target} synthetic signature".encode())
        (app / "Info.plist").write_bytes(plistlib.dumps({"CFBundleExecutable": "runner"}))
        exe = app / "runner"
        exe.write_bytes(f"{target} synthetic executable".encode())
        base = self.out / "installs" / target
        base.mkdir(parents=True)
        build = base / "build.json"
        build.write_text('{}\n')
        installed = {"target": target, "bundle_id": device.bundle(target), "app": str(app),
                     "codesign_resources_sha256": device.file_hash(signature), "executable_sha256": device.file_hash(exe),
                     "build_receipt": str(build), "build_receipt_sha256": device.file_hash(build),
                     "ue_packaged_run": RUN, **device.capture_binding(self.pack)}
        device.write_json(base / "installed.json", installed)
        return installed

    @staticmethod
    def rust_raw(remote):
        raw = valid_rust(remote)
        for observation in (raw["initial_render_profile"], raw["observed_render_profile"],
                            *(row["observed_render_profile"] for row in raw["checkpoints"])):
            observation["drawable_px"] = [16, 16]
        return raw

    @staticmethod
    def unreal_raw(remote):
        raw = valid_ue()
        raw.update(session=remote, viewport_width_px=16, viewport_height_px=16,
                   scene_view_unscaled_width_px=16, scene_view_unscaled_height_px=16)
        return raw

    def add_checkpoint_set(self):
        root = self.out / "captures" / "forward"
        rust = self.rust_raw(RUST_RUN)
        rust_report = root / "rust/CP01/report.json"
        for engine in ("rust", "unreal"):
            target = "rust" if engine == "rust" else "forward"
            for index, checkpoint in enumerate(("CP01", "CP02")):
                directory = root / engine / checkpoint
                directory.mkdir(parents=True)
                image = directory / "viewport.png"
                device.image_compare.encode_png_rgba(image, 16, 16, bytes([20, 110 + 30 * index, 180, 255]) * 256)
                remote = RUST_RUN if engine == "rust" else (SESSION if not index else "D" * 32)
                path = rust_report if engine == "rust" else directory / "session.json"
                if engine == "rust":
                    rust["checkpoints"][index].update(width=16, height=16, sha256=device.file_hash(image))
                else:
                    device.write_json(path, {**self.unreal_raw(remote), "checkpoint": checkpoint})
                device.write_json(directory / "prereceipt.json", {**self.installs[target], "mode": "checkpoints",
                                  "profile": "forward", "engine": engine, "checkpoint": checkpoint, "session": remote,
                                  "png_sha256": device.file_hash(image), "started_utc": self.start.isoformat(),
                                  "finished_utc": (self.start + timedelta(minutes=5)).isoformat()})
        device.write_json(rust_report, rust)
        for path in root.glob("*/*/prereceipt.json"):
            report = rust_report if path.parent.parent.name == "rust" else path.with_name("session.json")
            device.write_json(path.with_name("capture.json"), {**device.json_read(path), "report_sha256": device.file_hash(report)})
            path.unlink()

    def capture_replay(self, engine, *, raw_override=None, opted_in=True, run=1, fail=False):
        remote = RUST_REPLAY if engine == "rust" else UE_REPLAY
        if engine == "rust":
            raw = self.rust_raw(remote)
            raw.update(mode="replay", requested_measure_s=DURATION, observed_measure_s=DURATION + 0.013,
                       post_measurement_light_probe_checkpoint="CP02")
        else:
            raw = self.unreal_raw(remote)
            raw.update(checkpoint="", status="measurement_finished")
        if opted_in:
            raw.update(footprint_report(engine))
        if raw_override is not None:
            raw_override(raw)

        def wait(*argv):
            destination = next(value for value in argv if isinstance(value, Path) and value.name in ("report.json", "session.json"))
            device.write_json(destination, raw)
            return device.json_read(destination)

        fake = Mock(deadline=self.end)
        seen = []

        @contextmanager
        def launch(app_id, cmd_args, cap):
            seen.append((app_id, cmd_args, cap))
            yield Mock(), self.out / "stdout.log"

        fake.launch = launch
        fake.copy.side_effect = lambda app_id, source, destination: destination.write_bytes(b"stub game ticks\n")
        at = self.start + timedelta(minutes=10 if engine == "rust" else 20)
        with (patch.object(device.uuid, "uuid4", return_value=remote), patch.object(device, "wait_rust_report", side_effect=wait),
              patch.object(device, "wait_report", side_effect=wait), patch.object(device, "wait_new_session", return_value=remote),
              patch.object(device, "now", return_value=at), redirect_stdout(io.StringIO())):
            args = SimpleNamespace(**{**vars(self.args), "engine": engine, "footprint": opted_in, "run": run})
            if fail:
                with self.assertRaises(ValueError):
                    device.capture(fake, args, self.pack, replay=True)
            else:
                device.capture(fake, args, self.pack, replay=True)
        self.assertEqual(len(seen), 1)
        return self.out / "replays" / "forward" / engine / str(run), seen[0]

    def pair(self):
        command = ["--packs", str(self.out / "unused-packs"), "--out", str(self.out),
                   "footprint-pair", "--profile", "forward", "--run", "1"]
        log = io.StringIO()
        with (patch.object(device, "pack_data", return_value=self.pack), patch.object(device, "Device") as device_constructor,
              patch.object(device.subprocess, "run") as local_run, redirect_stdout(log)):
            status = device.main(command)
        device_constructor.assert_not_called()
        local_run.assert_not_called()
        return status, json.loads(log.getvalue())

    def test_devicectl_leaves_ue_footprint_flag_after_option_terminator(self):
        transport = device.Device(UDID, device.now() + timedelta(seconds=90), self.out)
        with patch.object(device.subprocess, "Popen", return_value=Mock(poll=Mock(return_value=0))) as popen:
            with transport.launch(device.bundle("forward"), ["-BenchFootprintV1"], 15):
                pass
        argv = popen.call_args.args[0]
        self.assertEqual(argv, ["xcrun", "devicectl", "device", "process", "launch", "--terminate-existing",
                                "--console", "--device", UDID, "--timeout", "14", "--json-output",
                                str(self.out / "001-launch.json"), device.bundle("forward"), "--", "-BenchFootprintV1"])
        self.assertEqual(device.json_read(self.out / "001-launch.command.json")["argv"], argv)

    def test_two_flagged_replays_pair_offline_through_the_original_gate(self):
        rust, launch_rust = self.capture_replay("rust")
        unreal, launch_ue = self.capture_replay("unreal")
        self.assertEqual(launch_rust, (device.bundle("rust"), device.rust_args("forward", RUST_REPLAY, "replay", ENTRY)
                                      + ["--footprint", "task-vm-v1"], 110))
        self.assertEqual(launch_ue, (device.bundle("forward"), ["-BenchFootprintV1"], 110))
        status, pair = self.pair()
        self.assertEqual(status, 0)
        self.assertEqual(pair["status"], "AVAILABLE")
        self.assertEqual(pair["schema"], footprint.PAIR_SCHEMA)
        self.assertEqual(pair["rust"]["sampled_peak_bytes"], 14_000)
        self.assertEqual(pair["rust"]["evidence_sha256"]["capture_sha256"], device.file_hash(rust / "capture.json"))
        self.assertEqual(pair["unreal"]["evidence_sha256"]["game_ticks_sha256"], device.file_hash(unreal / "game-ticks.csv"))
        self.assertAlmostEqual(pair["max_same_slot_read_start_skew_ms"], 83)

    def test_opt_in_rejects_ignored_shipping_flag_and_retains_raw_report_and_ticks(self):
        self.capture_replay("rust")
        directory, _ = self.capture_replay("unreal", raw_override=lambda raw: raw.pop("process_footprint"), fail=True)
        receipt = device.json_read(directory / "capture.json")
        self.assertEqual(receipt["footprint_protocol"], footprint.SCHEMA)
        self.assertEqual(receipt["footprint"]["status"], "UNAVAILABLE")
        self.assertEqual(receipt["report_sha256"], device.file_hash(directory / "session.json"))
        self.assertEqual(receipt["game_ticks_sha256"], device.file_hash(directory / "game-ticks.csv"))
        self.assertEqual(device.json_read(directory / "session.json")["status"], "measurement_finished")
        status, output = self.pair()
        self.assertEqual(status, 2)
        self.assertIn("lacks", output["reason"])

    def test_app_failure_keeps_its_own_failure_and_prevents_pairing(self):
        def interrupt(raw):
            raw.update(status="interrupted", error="background")

        self.capture_replay("unreal")
        directory, _ = self.capture_replay("rust", raw_override=interrupt, fail=True)
        self.assertEqual(device.json_read(directory / "report.json")["status"], "interrupted")
        self.assertEqual(device.json_read(directory / "capture.json")["footprint"],
                         {"status": "UNAVAILABLE", "reason": "Rust reported interrupted: background"})
        status, output = self.pair()
        self.assertEqual(status, 2)
        self.assertIn("Rust reported interrupted: background", output["reason"])

    def test_default_runs_keep_original_launch_arguments_and_receipt_shape(self):
        rust, launch_rust = self.capture_replay("rust", opted_in=False)
        unreal, launch_ue = self.capture_replay("unreal", opted_in=False)
        self.assertEqual(launch_rust[1], device.rust_args("forward", RUST_REPLAY, "replay", ENTRY))
        self.assertEqual(launch_ue[1], [])
        for directory in (rust, unreal):
            self.assertNotIn("footprint", device.json_read(directory / "capture.json"))
            self.assertNotIn("footprint_protocol", device.json_read(directory / "capture.json"))
        status, output = self.pair()
        self.assertEqual(status, 2)
        self.assertIn("did not request", output["reason"])

    def test_footprint_option_is_replay_only(self):
        args = ["--packs", str(self.out), "--out", str(self.out)]
        cli = device.parser()
        for action in ("checkpoint", "gate", "footprint-pair"):
            with self.subTest(action=action), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                action_args = ["--engine", "rust"] if action == "checkpoint" else []
                action_args += ["--run", "1"] if action == "footprint-pair" else []
                cli.parse_args(args + [action, "--profile", "forward", "--footprint", *action_args])
        replay = ["replay", "--profile", "forward", "--engine", "rust", "--run", "1"]
        self.assertFalse(cli.parse_args(args + replay).footprint)
        self.assertTrue(cli.parse_args(args + replay + ["--footprint"]).footprint)

    def test_pair_rejects_mutated_receipts_app_reports_and_gate(self):
        rust, _ = self.capture_replay("rust")
        unreal, _ = self.capture_replay("unreal")
        for path, description in ((rust / "report.json", "report hash"),
                                  (unreal / "game-ticks.csv", "game ticks hash"),
                                  (self.out / "gates/forward/all.json", "changed since verification"),
                                  (self.out / "installs/forward/installed.json", "Image gate evidence changed"),
                                  (self.out / "device-session.json", "Image gate evidence changed")):
            with self.subTest(path=path):
                original = path.read_bytes()
                path.write_bytes(original + b" ")
                status, output = self.pair()
                self.assertEqual(status, 2)
                self.assertIn(description, output["reason"])
                path.write_bytes(original)

    def test_pair_rejects_wrong_run_bundle_time_mode_and_unverified_summary(self):
        rust, _ = self.capture_replay("rust")
        self.capture_replay("unreal")
        path = rust / "capture.json"
        receipt = device.json_read(path)
        cases = (("run", True, "selected pair"), ("run", 2, "selected pair"),
                 ("bundle_id", device.bundle("forward"), "selected pair"), ("mode", "checkpoints", "selected pair"),
                 ("target_fps", 30, "selected pair"), ("manifest_sha256", "other", "selected pair"),
                 ("finished_utc", self.end.isoformat(), "authorized device window"),
                 ("started_utc", self.start.isoformat(), "overlap"),
                 ("footprint", {"status": "AVAILABLE", "sampled_peak_bytes": 21}, "raw sample verification"))
        # Put the replay nominally first and extend it to intersect UE's receipt.
        for key, value, reason in cases:
            with self.subTest(key=key, value=value):
                record = {**receipt, key: value}
                if reason == "overlap":
                    record["finished_utc"] = (self.start + timedelta(minutes=25)).isoformat()
                path.write_text(json.dumps(record))
                status, output = self.pair()
                self.assertEqual(status, 2)
                self.assertIn(reason, output["reason"])
                self.assertNotIn("rust", output)

    def test_pair_rejects_reused_remote_session_even_with_different_case(self):
        self.capture_replay("rust")
        self.capture_replay("unreal")
        other = self.out / "replays/forward/unreal/2/capture.json"
        other.parent.mkdir()
        device.write_json(other, {"session": UE_REPLAY.lower()})
        status, output = self.pair()
        self.assertEqual(status, 2)
        self.assertIn("session reused", output["reason"])

    def test_pair_recomputes_wire_even_after_hash_is_changed_with_report(self):
        rust, _ = self.capture_replay("rust")
        self.capture_replay("unreal")
        report_path = rust / "report.json"
        report = device.json_read(report_path)
        report["process_footprint"]["samples"][1].update(trigger_elapsed_s=None, read_start_s=None, read_end_s=None,
                                                        bytes=None, reason="missing_tick")
        report_path.write_text(json.dumps(report))
        capture_path = rust / "capture.json"
        capture = device.json_read(capture_path)
        capture_path.write_text(json.dumps({**capture, "report_sha256": device.file_hash(report_path)}))
        status, output = self.pair()
        self.assertEqual(status, 2)
        self.assertIn("Incomplete footprint sample coverage", output["reason"])
        self.assertNotIn("rust", output)


if __name__ == "__main__":
    unittest.main()
