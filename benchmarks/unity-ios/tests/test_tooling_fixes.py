"""Tests for the tooling fixes of the first device run (out/unity-ios-phase0/benchmark-run-2026-12-16.md):
transient devicectl launch failures are retried (and only those), measuring commands exit non-zero
on a failed record, startup records of different clocks are not compared, `idle --metal-trace`
records a trace for Rust too, the Rust checkpoint screenshots are bound to the measured Release app,
and the Unity export may not modify tracked files."""

from __future__ import annotations

import copy
import json
import plistlib
import subprocess
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from typing import Any
from unittest import mock

BENCH_ROOT = Path(__file__).resolve().parents[1]
for sub in ("analysis", "build", "deploy", "capture", "reporting", "environment"):
    sys.path.insert(0, str(BENCH_ROOT / "scripts" / sub))
sys.path.insert(0, str(BENCH_ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_rust_ios  # noqa: E402
import build_unity_ios  # noqa: E402
import cli  # noqa: E402
import compare  # noqa: E402
import deploy_ios  # noqa: E402
import generate_report  # noqa: E402
import image_compare  # noqa: E402
import parse_xctrace  # noqa: E402
from test_build_binding import _bound_gate, _commit, _git, _pair, _summary  # noqa: E402
from test_gates_and_provenance import GATE_SPEC, _write_shots  # noqa: E402
from test_stats_and_schema import SYNTHETIC_RUST_BUILD, SYNTHETIC_RUST_CAPTURE, _synthetic_run  # noqa: E402

# devicectl's output for the failure seen on the device (every one of the ~90 failed launches).
TRANSIENT_OUTPUT = (
    "ERROR: The application failed to launch. (com.apple.dt.CoreDeviceError error 10002 (0x2712))\n"
    "       ----------------------------------------\n"
    "           The operation couldn’t be completed. Invalid argument (NSPOSIXErrorDomain error 22 (0x16))\n"
)
NOT_INSTALLED_OUTPUT = (
    "ERROR: The application failed to launch. (com.apple.dt.CoreDeviceError error 10002 (0x2712))\n"
    "           The request was denied by service delegate (FBSOpenApplicationServiceErrorDomain error 1 (0x1))\n"
)
OTHER_CODE_OUTPUT = "ERROR: Unable to locate device. (com.apple.dt.CoreDeviceError error 1000 (0x3E8))\n           Invalid argument (NSPOSIXErrorDomain error 22 (0x16))\n"
DONE_OUTPUT = 'Launched application\nW3D-PHASE0-DONE {"status": "PASS", "metrics": {}}\n'


class FakeDeviceTool:
    """devicectl/simctl faked: `installed` bundle ids, uninstalls recorded."""

    def __init__(self, installed: set[str] | None = None) -> None:
        self.installed = set(installed or ())
        self.uninstalled: list[str] = []
        self.calls: list[list[str]] = []

    def __call__(self, cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        self.calls.append(cmd)
        if cmd[:5] == ["xcrun", "devicectl", "device", "info", "apps"]:
            out = Path(cmd[cmd.index("--json-output") + 1])
            apps = [{"bundleIdentifier": b, "name": b} for b in sorted(self.installed | {"com.example.other"})]
            out.write_text(json.dumps({"info": {}, "result": {"apps": apps}}), encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, "", "")
        if cmd[:3] == ["xcrun", "simctl", "get_app_container"]:
            return subprocess.CompletedProcess(cmd, 0 if cmd[4] in self.installed else 2, "", "")
        if cmd[:5] == ["xcrun", "devicectl", "device", "uninstall", "app"] or cmd[:3] == ["xcrun", "simctl", "uninstall"]:
            self.uninstalled.append(cmd[-1])
            self.installed.discard(cmd[-1])
            return subprocess.CompletedProcess(cmd, 0, "", "")
        if cmd[:5] == ["xcrun", "devicectl", "device", "install", "app"]:
            return subprocess.CompletedProcess(cmd, 0, "", "")
        raise AssertionError(f"unexpected command {cmd}")


GATE_SCENES_2 = {"S02": {"density": "default", "checkpoints": 2}}


def fake_exporter(indices: dict | None = None, names: list[str] | None = None) -> Any:
    """An `export_xcresult_capture` that writes two S02 PNGs and the indices the app reported."""

    def export(xcresult: Path, out_dir: Path, work_dir: Path) -> tuple[list[str], dict]:
        written = names if names is not None else ["S02_default_CP01.png", "S02_default_CP02.png"]
        out_dir.mkdir(parents=True, exist_ok=True)
        for i, name in enumerate(written):
            (out_dir / name).write_bytes(b"png" + bytes([i]))
        default = {"S02_default": {"scene": "S02", "density": "default", "count": 2, "shots": [
            {"expected": i, "reported_before": i, "reported_after": i} for i in (1, 2)
        ]}}
        return sorted(written), (default if indices is None else indices)

    return export


def hermetic_capture_kwargs(tmp: Path, exporter: Any = None, tool: FakeDeviceTool | None = None) -> dict[str, Any]:
    return {
        "gate_scenes": GATE_SCENES_2,
        "exporter": exporter or fake_exporter(),
        "device_tool": tool or FakeDeviceTool(),
        "ledger_path": tmp / "ledger.json",
    }


def no_build_summaries(root: Path) -> Any:
    """Point the build summaries at missing files (the compare filter then cannot filter by build)."""
    stack = __import__("contextlib").ExitStack()
    stack.enter_context(mock.patch.object(deploy_ios, "BUILD_SUMMARY_PATH", root / "no-rust-summary.json"))
    stack.enter_context(mock.patch.object(deploy_ios, "UNITY_SUMMARY_PATH", root / "no-unity-summary.json"))
    return stack


class FakeLauncher:
    """Returns the given outputs in order, one per launch."""

    def __init__(self, outputs: list[str]) -> None:
        self.outputs = list(outputs)
        self.calls = 0

    def __call__(self, cmd: list[str], timeout_s: float) -> tuple[str, int | None]:
        self.calls += 1
        out = self.outputs.pop(0)
        return out, (1 if "ERROR" in out else None)


class TestLaunchRetry(unittest.TestCase):
    """Bug 1: transient `devicectl ... launch` failures are retried with backoff and logged."""

    def test_classification_by_error_chain(self) -> None:
        self.assertEqual(
            deploy_ios.parse_launch_errors(TRANSIENT_OUTPUT),
            [("com.apple.dt.CoreDeviceError", 10002), ("NSPOSIXErrorDomain", 22)],
        )
        transient, desc = deploy_ios.classify_launch_failure(TRANSIENT_OUTPUT)
        self.assertTrue(transient)
        self.assertEqual(desc, "com.apple.dt.CoreDeviceError 10002 / NSPOSIXErrorDomain 22")
        # 10002 with another cause, POSIX 22 under another top-level code, no error, or an app that
        # ran (its DONE line) are real results: not retried.
        for output in (NOT_INSTALLED_OUTPUT, OTHER_CODE_OUTPUT, DONE_OUTPUT, "", DONE_OUTPUT + TRANSIENT_OUTPUT):
            self.assertFalse(deploy_ios.classify_launch_failure(output)[0], output)
        self.assertIsNone(deploy_ios.classify_launch_failure(DONE_OUTPUT)[1])

    def test_retries_transient_then_launches(self) -> None:
        launcher = FakeLauncher([TRANSIENT_OUTPUT, TRANSIENT_OUTPUT, DONE_OUTPUT])
        waits: list[float] = []
        with tempfile.TemporaryDirectory() as t:
            out, attempts = deploy_ios.launch_with_retry(["devicectl"], 10, log_dir=Path(t), launcher=launcher, sleep=waits.append)
            self.assertEqual(sorted(p.name for p in Path(t).iterdir()), ["launch-attempt-1.log", "launch-attempt-2.log"])
        self.assertEqual(out, DONE_OUTPUT)
        self.assertEqual(launcher.calls, 3)
        self.assertEqual(waits, list(deploy_ios.LAUNCH_BACKOFF_S[:2]))
        self.assertEqual([a["outcome"] for a in attempts], ["transient_failure_retried", "transient_failure_retried", "launched"])
        self.assertEqual([a.get("backoff_s") for a in attempts], [3.0, 6.0, None])
        self.assertIn("10002", attempts[0]["error"])

    def test_bounded_and_real_failures_not_retried(self) -> None:
        launcher = FakeLauncher([TRANSIENT_OUTPUT] * 10)
        waits: list[float] = []
        _, attempts = deploy_ios.launch_with_retry(["devicectl"], 10, launcher=launcher, sleep=waits.append)
        self.assertEqual(launcher.calls, deploy_ios.LAUNCH_MAX_ATTEMPTS)
        self.assertEqual(len(waits), deploy_ios.LAUNCH_MAX_ATTEMPTS - 1)
        self.assertEqual(attempts[-1]["outcome"], "transient_failure_gave_up")
        for output, outcome in ((NOT_INSTALLED_OUTPUT, "failed"), (DONE_OUTPUT, "launched")):
            launcher = FakeLauncher([output, DONE_OUTPUT])
            _, attempts = deploy_ios.launch_with_retry(["devicectl"], 10, launcher=launcher, sleep=lambda _s: None)
            self.assertEqual((launcher.calls, [a["outcome"] for a in attempts]), (1, [outcome]))

    def test_retries_are_in_the_run_record(self) -> None:
        launcher = FakeLauncher([TRANSIENT_OUTPUT, DONE_OUTPUT])
        with _FakeDevice() as dev, mock.patch.object(deploy_ios, "_launch_with_console", launcher), mock.patch.object(deploy_ios.time, "sleep"):
            rec = dev.run(engine="unity", mode="bench")
        self.assertEqual(rec["status"], "PASS")
        self.assertEqual([a["outcome"] for a in rec["launch_attempts"]], ["transient_failure_retried", "launched"])
        launcher = FakeLauncher([TRANSIENT_OUTPUT] * 4)
        with _FakeDevice() as dev, mock.patch.object(deploy_ios, "_launch_with_console", launcher), mock.patch.object(deploy_ios.time, "sleep"):
            rec = dev.run(engine="unity", mode="bench")
        self.assertEqual(rec["status"], "FAIL")
        self.assertIn("launch failed after 4 attempt(s)", " ".join(rec["errors"]))


class TestExitCodes(unittest.TestCase):
    """Bug 1: every measuring command exits non-zero when a record FAILs."""

    @staticmethod
    def _rec(status: str) -> dict:
        return {"run_id": f"r-{status}", "status": status}

    def test_record_exit_code(self) -> None:
        self.assertEqual(deploy_ios.record_exit_code([self._rec("PASS"), self._rec("PROVISIONAL")]), 0)
        for bad in ("FAIL", "INVALID", "BLOCKED"):
            self.assertEqual(deploy_ios.record_exit_code([self._rec("PASS"), self._rec(bad)]), 1)
        self.assertEqual(deploy_ios.record_exit_code([]), 1)

    def test_startup_idle_run_and_pairs_commands(self) -> None:
        builds = tempfile.TemporaryDirectory()
        self.addCleanup(builds.cleanup)
        builds_dir = Path(builds.name)
        app = builds_dir / "DerivedData-unity" / "Build" / "Products" / "Release-iphoneos" / "UnityBench.app"
        app.mkdir(parents=True)
        parser = cli.build_parser()
        commands = [
            ["startup", "--engine", "rust", "--trials", "3"],
            ["startup", "--engine", "unity", "--trials", "2"],
            ["idle", "--engine", "rust"],
            ["idle", "--engine", "unity", "--metal-trace"],
            ["run", "--scene", "S09", "--engine", "rust"],
            ["run-pairs", "--scene", "S09", "--trials", "2"],
        ]
        for argv in commands:
            cases = [(["PASS"], 0), (["FAIL"], 1), (["PROVISIONAL"], 0)]
            if argv[0] in ("startup", "run-pairs"):  # several records: a later FAIL counts too
                cases.append((["PASS", "FAIL"], 1))
            for statuses, expected in cases:
                seq = iter(statuses * 4)

                def fake(**kwargs: Any) -> dict:
                    return self._rec(next(seq))

                with (
                    mock.patch.object(deploy_ios, "BUILDS_DIR", builds_dir),
                    mock.patch.object(deploy_ios, "run_rust_device", fake),
                    mock.patch.object(deploy_ios, "run_unity_device", fake),
                    mock.patch("builtins.print"),
                ):
                    args = parser.parse_args(argv)
                    self.assertEqual(args.func(args), expected, (argv, statuses))

    def test_deploy_script_main_exit_code(self) -> None:
        with mock.patch.object(deploy_ios, "run_rust_device", return_value=self._rec("FAIL")), mock.patch.object(sys, "argv", ["deploy_ios.py"]), mock.patch("builtins.print"):
            self.assertEqual(deploy_ios.main(), 1)


def _startup_run(run_id: str, engine: str, source: str | None, first_ms: float) -> dict:
    rec = _synthetic_run(run_id, engine)
    rec.update(scenario="S09", scene_density="1x", measurement_method="app_startup")
    rec["baseline_id"] = "B1" if engine == "rust" else "U0"
    rec["metrics"] = {"startup_first_presented_ms": first_ms, "phys_footprint_peak_mb": 80.0 if engine == "rust" else 90.0}
    if source is not None:
        rec["startup_clock"] = {"source": source}
    return rec


SAME = "process_start_to_first_present_submit_v1"


class TestStartupClock(unittest.TestCase):
    """Bug 2: startup records are compared only if both engines measured with the same clock."""

    def _gate(self, r: dict, u: dict) -> dict:
        return _bound_gate(r, u, density="1x")

    def test_same_clock_compares(self) -> None:
        r = [_startup_run(f"r{i}", "rust", SAME, ms) for i, ms in enumerate((500.0, 520.0, 540.0))]
        u = [_startup_run(f"u{i}", "unity", SAME, ms) for i, ms in enumerate((800.0, 820.0))]
        comp = compare.compare_startup_runs(r, u, visual_gate=self._gate(r[0], u[0]))
        self.assertEqual(comp["status"], "PASS", comp["reason"])
        self.assertEqual(comp["startup_clock"], SAME)
        m = comp["metrics"]["startup_first_presented_ms"]
        self.assertEqual((m["rust_median"], m["unity_median"], m["n_rust"], m["n_unity"]), (520.0, 810.0, 3, 2))
        self.assertAlmostEqual(m["improvement"], 1 - 520.0 / 810.0)
        self.assertNotIn("startup_interactive_response_ms", comp["metrics"])

    def test_different_or_unknown_clocks_refused(self) -> None:
        cases = [
            ("process_start_to_end_of_first_frame_v1", SAME, "differ"),
            (None, SAME, "without a clock source"),  # a Unity record of the old realtimeSinceStartup clock
            (SAME, None, "without a clock source"),
        ]
        for rust_src, unity_src, why in cases:
            r = [_startup_run("r0", "rust", rust_src, 500.0)]
            u = [_startup_run("u0", "unity", unity_src, 20.0)]
            comp = compare.compare_startup_runs(r, u, visual_gate=self._gate(r[0], u[0]))
            self.assertEqual(comp["status"], "INVALID", (rust_src, unity_src))
            self.assertIn(why, comp["reason"])
            self.assertFalse(comp["headline_valid"])
        r = [_startup_run("r0", "rust", SAME, 500.0), _startup_run("r1", "rust", "other_v1", 500.0)]
        u = [_startup_run("u0", "unity", SAME, 20.0)]
        self.assertIn("mix clock sources", compare.compare_startup_runs(r, u, visual_gate=self._gate(r[0], u[0]))["reason"])

    def test_cli_compare_startup_and_report_clock_column(self) -> None:
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            runs = [_startup_run("r0", "rust", SAME, 500.0), _startup_run("u0", "unity", None, 20.0)]
            for rec in runs:
                d = root / "runs" / rec["run_id"]
                d.mkdir(parents=True)
                (d / "measurements.json").write_text(json.dumps(rec), encoding="utf-8")
            with mock.patch.object(cli, "OUT_ROOT", root), no_build_summaries(root), mock.patch("builtins.print"):
                # All records: the clock-less Unity record makes the comparison INVALID.
                args = cli.build_parser().parse_args(["compare", "--scene", "S09", "--density", "1x", "--kind", "startup", "--include-all-records"])
                self.assertEqual(args.func(args), 1)
            comp = json.loads((root / "comparisons" / "compare-startup-S09-1x.json").read_text(encoding="utf-8"))
            self.assertEqual(comp["status"], "INVALID")
            self.assertFalse(comp["record_filter"]["applied"])
            self.assertIn("Startup clocks not comparable", comp["reason"])
            generate_report.generate_report(out_root=root)
            md = (root / "reports" / "phase0-report.md").read_text(encoding="utf-8")
            self.assertIn(f"| {SAME} |", md)
            self.assertIn("| unknown |", md)

    def test_run_record_carries_the_apps_clock(self) -> None:
        payload = {"status": "PASS", "metrics": {"startup_first_presented_ms": 512.0}, "startup_clock": {"source": SAME, "origin": "p_starttime"}}
        with _FakeDevice(payload) as dev, mock.patch.object(deploy_ios, "_launch_with_console", FakeLauncher([dev.done_line()])):
            rec = dev.run(engine="unity", mode="startup")
        self.assertEqual(rec["startup_clock"]["source"], SAME)
        self.assertEqual(compare.startup_clock_source(rec), SAME)
        old = {"status": "PASS", "metrics": {"startup_first_presented_ms": 23.0}}
        with _FakeDevice(old) as dev, mock.patch.object(deploy_ios, "_launch_with_console", FakeLauncher([dev.done_line()])):
            rec = dev.run(engine="unity", mode="startup")
        self.assertEqual(rec["startup_clock"], {"source": "unknown"})

    def test_both_apps_write_the_same_source(self) -> None:
        swift = (BENCH_ROOT / "rust-ios" / "Sources" / "Common" / "ProcessClock.swift").read_text(encoding="utf-8")
        cs = (BENCH_ROOT / "unity" / "Assets" / "Scripts" / "BenchRunner.cs").read_text(encoding="utf-8")
        self.assertIn(f'firstPresentSource = "{SAME}"', swift)
        self.assertIn(f'FirstPresentClockSource = "{SAME}"', cs)
        # The C# P/Invoke declarations match the plugin's exported C functions.
        mm = (BENCH_ROOT / "unity" / "Assets" / "Plugins" / "iOS" / "BenchSignpost.mm").read_text(encoding="utf-8")
        for decl, native in (
            ("static extern double w3d_unity_ms_since_process_start();", "double w3d_unity_ms_since_process_start(void)"),
            ("static extern IntPtr w3d_unity_first_present_event_func();", "void *w3d_unity_first_present_event_func(void)"),
            ("static extern double w3d_unity_first_present_ms();", "double w3d_unity_first_present_ms(void)"),
        ):
            self.assertIn(decl, cs)
            self.assertIn(native, mm)
        self.assertIn("FirstPresentEventId = 0x57334450", cs)
        self.assertIn("kW3DFirstPresentEvent = 0x57334450", mm)


class TestIdleTrace(unittest.TestCase):
    """Bug 4: `idle --metal-trace` records a Metal System Trace for Rust too and feeds every idle
    window into the record."""

    def test_cli_passes_trace_for_both_engines(self) -> None:
        for engine in ("rust", "unity"):
            seen: dict[str, Any] = {}

            def fake(**kwargs: Any) -> dict:
                seen.update(kwargs)
                return {"run_id": "x", "status": "PASS"}

            with mock.patch.object(deploy_ios, "run_rust_device", fake), mock.patch.object(deploy_ios, "run_unity_device", fake), mock.patch("builtins.print"):
                args = cli.build_parser().parse_args(["idle", "--engine", engine, "--metal-trace"])
                self.assertEqual(args.func(args), 0)
            self.assertTrue(seen.get("with_metal_trace"), engine)
            self.assertEqual(seen.get("mode"), "idle")
            self.assertEqual(seen.get("multi_engine_idle", engine == "rust"), engine == "rust")

    def test_window_summaries(self) -> None:
        windows = [
            {"name": "idle-window", "message": "static_scene", "start_ns": 0, "end_ns": 5_000_000_000},
            {"name": "idle-window", "message": "multi_engine_m2", "start_ns": 6_000_000_000, "end_ns": 9_000_000_000},
        ]
        gpu = [(7_000_000_000, 7_002_000_000), (7_001_000_000, 7_003_000_000), (8_000_000_000, 8_001_000_000)]
        frames = [(s, e, f"f{i}") for i, (s, e) in enumerate(gpu)]
        quiet, m2 = (parse_xctrace.window_gpu_summary(w, gpu, frames) for w in windows)
        self.assertEqual((quiet["gpu_busy_ms"], quiet["gpu_frames"]), (0.0, 0))
        self.assertEqual((m2["gpu_busy_ms"], m2["gpu_frames"]), (4.0, 3))
        idle = deploy_ios.idle_trace_metrics({"per_window": [quiet, m2]})
        # The M2 probe is reported per window but is not a quiet window.
        self.assertEqual((idle["idle_trace_gpu_busy_ms"], idle["idle_trace_gpu_frames"]), (0.0, 0))
        self.assertEqual([w["label"] for w in idle["idle_trace_windows"]], ["static_scene", "multi_engine_m2"])
        self.assertIsNone(deploy_ios.idle_trace_disagreement("rust", {"single_engine_zero_submissions": True}, idle))
        busy = deploy_ios.idle_trace_metrics({"per_window": [m2 | {"message": "after_upload"}]})
        self.assertIn("although the app counted zero submissions", deploy_ios.idle_trace_disagreement("rust", {"single_engine_zero_submissions": True}, busy) or "")
        unity = deploy_ios.idle_trace_metrics({"per_window": [quiet | {"message": "S09:1x"}]})
        self.assertEqual(unity["idle_trace_gpu_frames"], 0)
        self.assertIn("no idle-window", deploy_ios.idle_trace_disagreement("unity", {}, deploy_ios.idle_trace_metrics({})) or "")

    def test_rust_idle_trace_reaches_the_record(self) -> None:
        payload = {"status": "PASS", "metrics": {"single_engine_zero_submissions": True, "m2_regression_observed": False}}
        per_window = [
            {"name": "idle-window", "message": name, "duration_ms": 5000.0, "gpu_busy_ms": busy, "gpu_frames": frames}
            for name, busy, frames in (("static_scene", 0.0, 0), ("after_camera_stop", 0.0, 0), ("after_upload", 0.0, 0), ("multi_engine_m2", 0.0, 0))
        ]
        summary = {"gpu_busy_total_ms": 0.0, "estimated_gpu_frames": 0, "per_window": per_window}
        with _FakeDevice(payload) as dev, mock.patch.object(deploy_ios, "parse_metal_trace", return_value=summary) as parse:
            rec = dev.run(engine="rust", mode="idle", with_metal_trace=True)
        self.assertEqual(rec["measurement_method"], "xctrace_metal_system_trace")
        self.assertEqual(parse.call_args.kwargs["signpost_name"], "idle-window")
        self.assertEqual(rec["metrics"]["idle_trace_gpu_frames"], 0)
        self.assertEqual(len(rec["metrics"]["idle_trace_windows"]), 4)
        self.assertEqual(rec["status"], "PASS")
        # The trace covers the whole Rust idle suite, not just warmup + settle + measure.
        limit = dev.xctrace_cmd[dev.xctrace_cmd.index("--time-limit") + 1]
        self.assertGreaterEqual(int(limit.rstrip("s")), int(deploy_ios.RUST_IDLE_SUITE_S))
        # GPU work in a quiet window while the app counted none: PROVISIONAL with a warning.
        per_window[1] = dict(per_window[1], gpu_busy_ms=1.5, gpu_frames=2)
        with _FakeDevice(payload) as dev, mock.patch.object(deploy_ios, "parse_metal_trace", return_value=summary):
            rec = dev.run(engine="rust", mode="idle", with_metal_trace=True)
        self.assertEqual(rec["status"], "PROVISIONAL")
        self.assertIn("idle trace shows 2 GPU frame(s)", " ".join(rec["warnings"]))


class TestCaptureBinding(unittest.TestCase):
    """Bug 5: the Rust screenshots must come from the Release app the gate's build made."""

    def _gate(self, tmp: Path, capture: dict | None, build: dict | None = None) -> dict:
        r, u = _pair()
        doc = image_compare.validate_images(
            _write_shots(tmp / "rust", {1: (200, 80, 40), 2: (40, 200, 80)}),
            _write_shots(tmp / "unity", {1: (200, 80, 40), 2: (40, 200, 80)}),
            GATE_SPEC,
            rust_baseline="B1",
            path_root=tmp,
            rust_build=image_compare.rust_build_identity(build or r[0]["build"]),
            unity_build=image_compare.unity_build_identity(u[0]),
            manifest_hashes={"S02": r[0]["scene_manifest_hash"]},
            rust_capture=image_compare.rust_capture_identity(capture) if capture is not None else None,
        )
        path = tmp / "visual-equivalence-b1.json"
        path.write_text(json.dumps(doc), encoding="utf-8")
        return image_compare.load_visual_gate(path, "S02", "default", "B1", GATE_SPEC)

    def test_capture_of_the_measured_app_passes(self) -> None:
        r, u = _pair()
        with tempfile.TemporaryDirectory() as t:
            gate = self._gate(Path(t), SYNTHETIC_RUST_CAPTURE)
        self.assertEqual(gate["binding"]["rust_capture"]["app_fingerprint"], SYNTHETIC_RUST_CAPTURE["app_fingerprint"])
        self.assertEqual(compare.compare_paired_runs(r, u, visual_gate=gate)["status"], "PASS")

    def test_other_or_unknown_capture_app_invalidates(self) -> None:
        r, u = _pair()
        cases = [
            (None, "not identified"),
            (dict(SYNTHETIC_RUST_CAPTURE, app_fingerprint="e" * 64), "captured by app eeeeeeeeeeee, not the gated build's app"),
            (dict(SYNTHETIC_RUST_CAPTURE, configuration="Debug"), "captured by a Debug app"),
        ]
        for capture, why in cases:
            with tempfile.TemporaryDirectory() as t:
                gate = self._gate(Path(t), capture)
            self.assertEqual(gate["status"], "PASS")  # the images match ...
            comp = compare.compare_paired_runs(r, u, visual_gate=gate)  # ... but are no evidence
            self.assertEqual(comp["status"], "INVALID", why)
            self.assertIn(why, comp["reason"])
        # Runs of another Rust app than the gate's (same SHA, rebuilt app) are rejected too.
        other = copy.deepcopy(r)
        other[0]["build"]["app_fingerprint"] = "e" * 64
        with tempfile.TemporaryDirectory() as t:
            gate = self._gate(Path(t), SYNTHETIC_RUST_CAPTURE)
        self.assertIn("Rust runs are not the build", compare.compare_paired_runs(other, u, visual_gate=gate)["reason"])

    def test_gate_without_capture_binding_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t)
            self._gate(tmp, SYNTHETIC_RUST_CAPTURE)
            doc = json.loads((tmp / "visual-equivalence-b1.json").read_text(encoding="utf-8"))
            self.assertEqual(doc["schema_version"], "3.2.0")
            old = dict(doc, schema_version="3.0.0")
            del old["provenance"]["rust_capture"]
            (tmp / "old.json").write_text(json.dumps(old), encoding="utf-8")
            gate = image_compare.load_visual_gate(tmp / "old.json", "S02", "default", "B1", GATE_SPEC)
        self.assertEqual(gate["status"], "SCHEMA_ERROR")
        self.assertIn("predates capture binding", gate["reason"])

    def _derived(self, root: Path, configuration: str = "Release", sdk: str = "iphoneos") -> tuple[Path, Path]:
        products = root / "Build" / "Products"
        app = products / f"{configuration}-{sdk}" / "WGPU3DBench.app"
        app.mkdir(parents=True)
        (app / "WGPU3DBench").write_bytes(b"release binary")
        xctestrun = {
            "TestConfigurations": [
                {"TestTargets": [{"UITargetAppPath": f"__TESTROOT__/{configuration}-{sdk}/WGPU3DBench.app"}]}
            ]
        }
        with (products / f"WGPU3DBench_{sdk}27.2-arm64.xctestrun").open("wb") as fh:
            plistlib.dump(xctestrun, fh)
        return root, app

    def _summary_for(self, tmp: Path, app: Path) -> Path:
        summary = _summary()
        summary["builds"][1]["app_fingerprint"] = build_rust_ios.app_fingerprint(app)
        path = tmp / "rust-build-summary.json"
        path.write_text(json.dumps(summary), encoding="utf-8")
        return path

    def test_capture_runs_ui_tests_on_the_release_app(self) -> None:
        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t)
            derived, app = self._derived(tmp / "dd")
            summary_path = self._summary_for(tmp, app)
            calls: list[list[str]] = []

            def runner(cmd: list[str], check: bool = False) -> subprocess.CompletedProcess:
                calls.append(cmd)
                Path(cmd[cmd.index("-resultBundlePath") + 1]).mkdir(parents=True)
                return subprocess.CompletedProcess(cmd, 0)

            hermetic = hermetic_capture_kwargs(tmp)
            rec = deploy_ios.capture_rust_checkpoints(tmp / "cap", destination="platform=iOS,id=X", derived=derived, summary_path=summary_path, runner=runner, **hermetic)
            self.assertEqual(rec["status"], "PASS", rec["problems"])
            self.assertEqual(calls[0][:2], ["xcodebuild", "test-without-building"])
            self.assertIn("-xctestrun", calls[0])
            self.assertEqual(rec["app_fingerprint"], build_rust_ios.app_fingerprint(app))
            self.assertEqual((rec["configuration"], rec["method"]), ("Release", deploy_ios.XCUITEST_CAPTURE_METHOD))
            self.assertEqual(rec["method_kind"], "screen")
            self.assertEqual(deploy_ios.load_capture_record(tmp / "cap" / "capture.json"), rec)
            self.assertNotIn("id=X", json.dumps(rec))  # no device id in the record
            ident = image_compare.rust_capture_identity(rec)
            build = image_compare.rust_build_identity(deploy_ios.rust_build_info(json.loads(summary_path.read_text())))
            # Bound to the build, but a screen capture: not comparable with Unity's back buffer.
            problems = image_compare.capture_binding_problems({"rust_build": build, "rust_capture": ident})
            self.assertEqual(len(problems), 1, problems)
            self.assertIn("differ in kind", problems[0])

            # The app changed while the tests ran: the capture is not bound to any build.
            def mutating(cmd: list[str], check: bool = False) -> subprocess.CompletedProcess:
                (app / "WGPU3DBench").write_bytes(b"rebuilt")
                return subprocess.CompletedProcess(cmd, 0)

            rec = deploy_ios.capture_rust_checkpoints(tmp / "cap2", destination="d", derived=derived, summary_path=summary_path, runner=mutating, **hermetic)
            self.assertIsNone(rec["app_fingerprint"])
            self.assertEqual(rec["status"], "FAIL")

    def test_capture_refuses_another_app(self) -> None:
        never = mock.Mock(side_effect=AssertionError("must not run the tests"))
        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t)
            derived, app = self._derived(tmp / "dd")
            summary_path = self._summary_for(tmp, app)
            (app / "WGPU3DBench").write_bytes(b"something else")  # not the app the summary records
            with self.assertRaisesRegex(RuntimeError, "not the app the build summary records"):
                deploy_ios.capture_rust_checkpoints(tmp / "cap", destination="d", derived=derived, summary_path=summary_path, runner=never, **hermetic_capture_kwargs(tmp))
            self.assertIn("is not the app", deploy_ios.rust_app_mismatch(json.loads(summary_path.read_text()), "WGPU3DBench", app) or "")
        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t)
            derived, app = self._derived(tmp / "dd")
            summary_path = self._summary_for(tmp, app)
            self.assertIsNone(deploy_ios.rust_app_mismatch(json.loads(summary_path.read_text()), "WGPU3DBench", app))
            # An .xctestrun that drives the Debug app (a plain `xcodebuild test`).
            for xr in (derived / "Build" / "Products").glob("*.xctestrun"):
                with xr.open("wb") as fh:
                    plistlib.dump({"TestConfigurations": [{"TestTargets": [{"UITargetAppPath": "__TESTROOT__/Debug-iphoneos/WGPU3DBench.app"}]}]}, fh)
            with self.assertRaisesRegex(RuntimeError, "not the Release WGPU3DBench.app"):
                deploy_ios.capture_rust_checkpoints(tmp / "cap", destination="d", derived=derived, summary_path=summary_path, runner=never, **hermetic_capture_kwargs(tmp))
            legacy = _summary()
            del legacy["builds"]
            (tmp / "legacy.json").write_text(json.dumps(legacy), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "no app fingerprint"):
                deploy_ios.capture_rust_checkpoints(tmp / "cap", destination="d", derived=derived, summary_path=tmp / "legacy.json", runner=never, **hermetic_capture_kwargs(tmp))

    def test_validate_images_records_the_capture(self) -> None:
        spec = {"visual_equivalence": dict(GATE_SPEC)}
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            shots = root / "runs" / "checkpoints-b1"
            _write_shots(shots / "screenshots", {1: (200, 80, 40), 2: (40, 200, 80)})
            _write_shots(root / "runs" / "checkpoints-u0" / "screenshots", {1: (200, 80, 40), 2: (40, 200, 80)})
            builds = root / "builds"
            builds.mkdir()
            (builds / "rust-build-summary.json").write_text(json.dumps(_summary()), encoding="utf-8")
            (builds / "unity-build-summary.json").write_text(
                json.dumps({"frozen_config": {"unity_version": "6000.7.0f1", "urp_version": "17.7.0"}, "builds": [{"name": "UnityBench", "app_fingerprint": "f" * 64}]}),
                encoding="utf-8",
            )
            record = dict(SYNTHETIC_RUST_CAPTURE, schema=deploy_ios.CAPTURE_RECORD_SCHEMA, baseline_id="B1")
            with mock.patch.object(cli, "OUT_ROOT", root), mock.patch.object(cli, "load_suite_spec", return_value=spec), mock.patch.object(
                deploy_ios, "BUILD_SUMMARY_PATH", builds / "rust-build-summary.json"
            ), mock.patch.object(deploy_ios, "UNITY_SUMMARY_PATH", builds / "unity-build-summary.json"), mock.patch("builtins.print"):
                args = cli.build_parser().parse_args(["validate-images", "--baseline", "B1"])
                self.assertEqual(args.func(args), 0)
                doc = json.loads((root / "comparisons" / "visual-equivalence-b1.json").read_text(encoding="utf-8"))
                self.assertEqual(doc["provenance"]["rust_capture"]["app_fingerprint"], "unknown")  # no capture.json yet
                (shots / "capture.json").write_text(json.dumps(record), encoding="utf-8")
                self.assertEqual(args.func(args), 0)
                doc = json.loads((root / "comparisons" / "visual-equivalence-b1.json").read_text(encoding="utf-8"))
                self.assertEqual(doc["provenance"]["rust_capture"], image_compare.rust_capture_identity(record))
                self.assertEqual(doc["provenance"]["rust_build"]["app_fingerprint"], SYNTHETIC_RUST_CAPTURE["app_fingerprint"])
                (shots / "capture.json").write_text(json.dumps(dict(record, baseline_id="B0")), encoding="utf-8")
                self.assertEqual(args.func(args), 2)
        self.assertEqual(cli.build_parser().parse_args(["capture-checkpoints"]).sdk, "iphoneos")


class TestUnityTrackedFiles(unittest.TestCase):
    """Bug 3: the Unity export may not modify tracked files."""

    def test_changed_tracked_files(self) -> None:
        with tempfile.TemporaryDirectory() as t:
            repo = Path(t)
            _git(repo, "init", "-q")
            _commit(repo, {"unity/Assets/Scenes/A.unity": "a\n", "unity/ProjectSettings/P.asset": "p\n", "other.txt": "o\n"}, "init")
            (repo / "unity" / "Assets" / "Scenes" / "A.unity").write_text("local edit\n", encoding="utf-8")  # before the build
            before = build_unity_ios.tracked_file_hashes(repo / "unity", repo)
            self.assertEqual(sorted(before), ["unity/Assets/Scenes/A.unity", "unity/ProjectSettings/P.asset"])
            (repo / "unity" / "Library").mkdir()
            (repo / "unity" / "Library" / "cache").write_text("untracked\n", encoding="utf-8")
            self.assertEqual(build_unity_ios.changed_tracked_files(before, build_unity_ios.tracked_file_hashes(repo / "unity", repo)), [])
            (repo / "unity" / "ProjectSettings" / "P.asset").write_text("re-serialized\n", encoding="utf-8")
            self.assertEqual(
                build_unity_ios.changed_tracked_files(before, build_unity_ios.tracked_file_hashes(repo / "unity", repo)),
                ["unity/ProjectSettings/P.asset"],
            )

    def test_exporter_does_not_save_existing_scenes(self) -> None:
        cs = (BENCH_ROOT / "unity" / "Assets" / "Editor" / "BenchmarkBuild.cs").read_text(encoding="utf-8")
        ensure = cs[cs.index("private static void EnsureScene") : cs.index("private static void CreateMainScene")]
        self.assertNotIn("SaveScene", ensure.split("create();")[1])
        self.assertIn("EnsureScene(BenchMainScenePath", cs)
        self.assertNotIn("CreateMainScene();\n", cs)


class _FakeDevice:
    """`deploy_ios._run_device` with every device tool faked: devicectl copy/info and xctrace."""

    def __init__(self, payload: dict | None = None) -> None:
        self.payload = payload or {"status": "PASS", "metrics": {}}
        self.xctrace_cmd: list[str] = []

    def done_line(self) -> str:
        return "Launched\n" + deploy_ios.DONE_MARKER + json.dumps(self.payload) + "\n"

    def __enter__(self) -> "_FakeDevice":
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self._patches = [
            mock.patch.object(deploy_ios, "RUNS_DIR", root / "runs"),
            mock.patch.object(deploy_ios, "MANIFESTS_DIR", root / "manifests"),
            mock.patch.object(deploy_ios, "read_device_facts", return_value={"model": "Phone", "product_type": "iPhone19,2", "os_version": "27.2"}),
            mock.patch.object(deploy_ios.subprocess, "run", side_effect=self._run),
            mock.patch.object(deploy_ios, "_launch_with_console", FakeLauncher([self.done_line()] * 8)),
        ]
        for p in self._patches:
            p.start()
        return self

    def __exit__(self, *exc: object) -> None:
        for p in reversed(self._patches):
            p.stop()
        self._tmp.cleanup()

    def _run(self, cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        if cmd[:3] == ["xcrun", "xctrace", "record"]:
            self.xctrace_cmd = cmd
            Path(cmd[cmd.index("--output") + 1]).mkdir(parents=True)
            return subprocess.CompletedProcess(cmd, 0, stdout=self.done_line(), stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    def run(self, engine: str, mode: str, with_metal_trace: bool = False) -> dict:
        build = dict(SYNTHETIC_RUST_BUILD) if engine == "rust" else {"build_id": "f" * 64}
        return deploy_ios._run_device(
            engine=engine,
            baseline_id="B1" if engine == "rust" else "U0",
            engine_version="v",
            build_configuration="Release",
            bundle_id="com.example.bench",
            process_name="Bench",
            scenario="S09",
            density="1x",
            mode=mode,
            with_metal_trace=with_metal_trace,
            udid="device",
            build_info=build,
        )


if __name__ == "__main__":
    unittest.main()
