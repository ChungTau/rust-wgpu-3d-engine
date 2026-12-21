"""Exercise the targeted trace recorder exclusively with fake subprocesses and app containers."""

from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timedelta, timezone
import fcntl
import io
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

SUITE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(SUITE), str(SUITE / "tests")]

import device
import trace_bundle as bundle
import trace_capture as capture
from test_trace_bundle import UDID, UE_SESSION, START, app_report, fake_exports, synthetic_context, write_device_receipts


class TraceCaptureTests(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name).resolve()
        self.now = START
        self.monotonic = 100 * bundle.NS
        self.context = synthetic_context(self.root)
        self.started, self.deadline = self.context.window
        self.start_by = self.now + timedelta(seconds=110)
        self.args = SimpleNamespace(action="replay", profile="forward", engine="unreal", fps=60,
                                    density="ifc_v1", run=1, footprint=True, start_by=self.start_by.isoformat(),
                                    out=self.root, packs=self.root)
        self.pack = self.context.pack
        self.api = self.context.api
        self.api.now = lambda: self.now
        self.dev = Mock(udid=UDID, deadline=self.deadline, start_by=self.start_by)
        self.dev.sessions.side_effect = [set(), {UE_SESSION}]
        self.dev.copy.side_effect = self.fake_copy
        self.directory = capture.session.slot(self.root, 1, "unreal")
        self.exit_reason = "exit(0)"
        self.spawn = Mock(side_effect=self.fake_run)
        self.local_session = Mock(return_value=self.context)
        self.approval = Mock(return_value=(3, self.context.approval_sha))
        self.patch(capture.subprocess, "run", self.spawn)
        self.patch(capture, "boot_id", lambda: "12345678-1234-1234-1234-123456789abc")
        self.patch(capture.time, "monotonic_ns", lambda: self.monotonic)
        self.patch(capture.session, "load_pack", lambda api, root, pack, check: pack)
        self.patch(capture.session, "session", self.local_session)
        self.patch(capture.session, "approval", self.approval)
        checked = capture.session.device_receipts

        def receipts(context, directory, state, check):
            if not (directory / "acquisition.json").exists():
                write_device_receipts(directory, state)
            return checked(context, directory, state, check)

        self.patch(capture.session, "device_receipts", receipts)
        bundle.write_json(self.root / "device-session.json", {
            "device_udid": UDID, "started_utc": self.started.isoformat(),
            "deadline_utc": self.deadline.isoformat(), **device.capture_binding(self.pack),
        })

    def advance(self, seconds):
        self.now += timedelta(seconds=seconds)
        self.monotonic += seconds * bundle.NS

    def patch(self, obj, name, replacement):
        patcher = patch.object(obj, name, replacement)
        patcher.start()
        self.addCleanup(patcher.stop)

    def write(self, parts, value):
        path = self.root.joinpath(*parts)
        path.parent.mkdir(parents=True, exist_ok=True)
        bundle.write_json(path, value)

    def fake_run(self, argv, **kwargs):
        self.assertGreaterEqual(kwargs["timeout"], 2)
        self.assertEqual(argv[:2], ["xcrun", "xctrace"])
        if argv[2] == "record":
            self.assertEqual(argv, capture.record_argv(UDID, self.directory, "unreal", ["-BenchFootprintV1"]))
            self.assertEqual(kwargs["timeout"], 110)
            trace = self.directory / "recording.trace"
            trace.mkdir()
            (trace / "SYNTHETIC").write_text("synthetic", encoding="utf-8")
            self.record_started = self.now
            self.advance(52)
        else:
            fake_exports(self.directory, "unreal", ["-BenchFootprintV1"], reason=self.exit_reason,
                         recording_start=self.record_started)(argv)
        return SimpleNamespace(returncode=0)

    def fake_copy(self, app_id, source, destination, *, cap):
        self.assertEqual(app_id, bundle.BUNDLES["unreal"])
        self.assertEqual(source, f"{device.UE_ROOT}/{UE_SESSION}/{destination.name}")
        self.assertGreaterEqual(cap, 2)
        if destination.name == "session.json":
            bundle.write_json(destination, app_report("unreal", UE_SESSION))
        else:
            destination.write_text("game_tick_interval_ms\n16.666667\n", encoding="utf-8")

    def capture(self):
        with redirect_stdout(io.StringIO()):
            capture._run_capture(self.api, self.dev, self.args, self.pack, origin=bundle.SYNTHETIC)

    def test_fixed_launch_one_run_and_offline_verification(self):
        self.capture()
        self.assertEqual([call.args[0][2] for call in self.spawn.call_args_list], ["record"] + ["export"] * 5)
        self.dev.launch.assert_not_called()
        self.assertEqual(self.dev.copy.call_count, 2)
        result = bundle._verify_synthetic_for_tests(self.context, self.directory)
        self.assertEqual(result["status"], "corroborated")
        self.assertEqual(result["data_origin"], "synthetic")
        with self.assertRaisesRegex(ValueError, "already consumed"):
            self.capture()
        self.assertEqual(self.spawn.call_count, 6)

    def test_unapproved_or_wrong_device_or_stale_gate_never_spawns(self):
        for error in (OSError("missing approval"), ValueError("wrong device approval"), ValueError("stale gate approval")):
            self.local_session.side_effect = error
            with self.assertRaises(type(error)):
                self.capture()
        self.spawn.assert_not_called()
        self.dev.sessions.assert_not_called()

    def test_timeout_consumes_slot_and_never_retries(self):
        self.spawn.side_effect = subprocess.TimeoutExpired("xctrace", 110)
        with self.assertRaises(subprocess.TimeoutExpired):
            self.capture()
        result = bundle.read_json(self.directory / "replay-trace.json")
        self.assertEqual((result["status"], result["shutdown"]), ("unavailable", "unknown"))
        self.dev.copy.assert_not_called()
        with self.assertRaisesRegex(ValueError, "already consumed"):
            self.capture()
        self.spawn.assert_called_once()

    def test_unknown_shutdown_denies_collection_and_following_engine(self):
        self.exit_reason = "unknown"
        with self.assertRaisesRegex(ValueError, "shutdown is unknown"):
            self.capture()
        self.dev.copy.assert_not_called()
        self.assertEqual(self.dev.sessions.call_count, 1)
        self.args.engine = "rust"
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self.capture()
        self.assertEqual(self.spawn.call_count, 6)

    def test_ambiguous_new_ue_session_stops_before_copy(self):
        self.dev.sessions.side_effect = [{"1" * 32}, {"1" * 32, UE_SESSION, "3" * 32}]
        with self.assertRaisesRegex(ValueError, "exactly one"):
            self.capture()
        self.dev.copy.assert_not_called()

    def test_gate_revalidation_error_prevents_device_activity(self):
        self.local_session.side_effect = ValueError("stale PNG")
        with self.assertRaisesRegex(ValueError, "stale PNG"):
            self.capture()
        self.dev.sessions.assert_not_called()
        self.spawn.assert_not_called()

    def test_pair_deadline_and_order_guard_before_recording(self):
        self.args.engine = "rust"
        with self.assertRaises(OSError):
            self.capture()
        self.args.engine = "unreal"
        self.now = self.deadline - timedelta(seconds=449)
        self.dev.start_by = self.deadline
        with self.assertRaisesRegex(ValueError, "deadline"):
            self.capture()
        self.spawn.assert_not_called()

    def test_recording_start_sample_must_precede_start_by(self):
        self.dev.start_by = self.now + timedelta(seconds=25)
        def check_existing_sessions(*args, **kwargs):
            self.advance(24)
            return set()

        self.dev.sessions.side_effect = check_existing_sessions
        open_file = Path.open

        def delayed_open(path, *args, **kwargs):
            file = open_file(path, *args, **kwargs)
            if path.name == "recorder.log":
                self.advance(2)
            return file

        with patch.object(Path, "open", delayed_open):
            with self.assertRaisesRegex(ValueError, "launch start deadline"):
                self.capture()
        self.spawn.assert_not_called()
        self.dev.copy.assert_not_called()
        self.assertEqual(bundle.read_json(self.directory / "replay-trace.json")["status"], "unavailable")

    def test_trace_device_call_rechecks_budget_after_writing_command(self):
        deadline = self.now + timedelta(seconds=20)
        scoped = device.Device(UDID, deadline, self.root)
        scoped.trace_budget = capture.Budget(self.api.now, lambda: self.monotonic, deadline, deadline)
        write_json = device.write_json

        def delayed_write(path, value):
            write_json(path, value)
            self.advance(21)

        with patch.object(device, "now", self.api.now), patch.object(device, "write_json", delayed_write):
            with self.assertRaisesRegex(ValueError, "deadline"):
                scoped.sessions(bundle.BUNDLES["unreal"], cap=15)
        self.spawn.assert_not_called()

    def test_recorder_overrun_stops_before_exports_and_copies(self):
        def record(argv, **kwargs):
            result = self.fake_run(argv, **kwargs)
            self.advance(59)
            return result

        self.spawn.side_effect = record
        with self.assertRaisesRegex(ValueError, "recorder exceeded"):
            self.capture()
        self.spawn.assert_called_once()
        self.dev.copy.assert_not_called()

    def test_publication_overrun_cannot_leave_corroborated_evidence(self):
        link_file = capture.os.link

        def delayed_link(src, dst):
            self.advance(130)
            link_file(src, dst)

        with patch.object(capture.os, "link", delayed_link):
            with self.assertRaisesRegex(ValueError, "deadline"):
                self.capture()
        self.assertEqual(bundle.read_json(self.directory / "replay-trace.json")["status"], "unavailable")
        with self.assertRaises(ValueError):
            bundle._verify_synthetic_for_tests(self.context, self.directory)

    def test_monotonic_deadline_beats_utc_clock_reversal(self):
        wall = Mock(return_value=self.now)
        mono = Mock(return_value=1000 * bundle.NS)
        budget = capture.Budget(wall, mono, self.deadline, self.start_by)
        budget.reserve(450)
        wall.return_value -= timedelta(seconds=90)
        mono.return_value += 179 * bundle.NS
        with self.assertRaisesRegex(ValueError, "disagreed"):
            budget.timeout(20)

    def test_prior_ue_report_tampering_blocks_next_slot_before_device_io(self):
        self.capture()
        path = self.directory / "session.json"
        report = bundle.read_json(path)
        report["unbound_change"] = True
        path.unlink()
        bundle.write_json(path, report)
        self.advance(91)
        self.dev.start_by = self.now + timedelta(seconds=110)
        self.args.engine = "rust"
        self.spawn.reset_mock()
        self.dev.sessions.reset_mock()
        self.dev.copy.reset_mock()
        with self.assertRaisesRegex(ValueError, "binding differs"):
            self.capture()
        self.spawn.assert_not_called()
        self.dev.sessions.assert_not_called()
        self.dev.copy.assert_not_called()
        self.assertFalse(capture.session.slot(self.root, 1, "rust").exists())

    def cli(self):
        return ["--packs", str(self.root), "--out", str(self.root), "--density", "ifc_v1",
                "--udid", UDID, "--started-at", self.started.isoformat(), "--deadline", self.deadline.isoformat(),
                "replay", "--engine", "unreal", "--profile", "forward", "--run", "1",
                "--start-by", self.start_by.isoformat(), "--footprint", "--trace-diagnostic"]

    def test_cli_holds_existing_lock_and_rejects_opt_in_abbreviation_and_duplicate(self):
        with (self.root / "device.lock").open("a") as lock, patch.object(device, "now", return_value=self.now), \
             patch.object(device, "pack_data", return_value=self.pack), \
             patch.object(capture, "run_capture") as run, redirect_stderr(io.StringIO()):
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.assertEqual(device.main(self.cli()), 1)
            self.assertEqual(device.main(self.cli() + ["--footprint"]), 1)
            for shortened in ("--trace", "--trace-diag"):
                with self.assertRaises(SystemExit) as error:
                    device.main(self.cli()[:-1] + [shortened])
                self.assertEqual(error.exception.code, 2)
            run.assert_not_called()
            self.spawn.assert_not_called()

    def test_30_fps_opt_in_rejected_before_pack_verification(self):
        with patch.object(device, "pack_data") as pack, redirect_stderr(io.StringIO()):
            self.assertEqual(device.main(["--fps", "30", *self.cli()]), 1)
        pack.assert_not_called()

    def test_rust_argv_uses_existing_exact_replay_nonce_and_footprint(self):
        entry = self.pack[0]
        nonce = "12345678-1234-1234-1234-123456789abc"
        argv = capture.record_argv(UDID, self.directory, "rust",
                                   [*device.rust_args("forward", nonce, "replay", entry), *bundle.footprint.FLAGS["rust"]])
        self.assertEqual(argv[13:], [
            "--launch", "--", bundle.BUNDLES["rust"], "--scene", "U03", "--density", "ifc_v1",
            "--profile", "forward", "--target-fps", "60", "--mode", "replay", "--run-id", nonce,
            "--footprint", "task-vm-v1",
        ])


if __name__ == "__main__":
    unittest.main()
