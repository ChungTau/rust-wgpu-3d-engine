"""Tests for the bugs the device verification of the tooling fixes found
(out/unity-ios-phase0/tooling-device-verify.md):

1. Checkpoint screenshots are anchored to the app's checkpoint signal, and a capture with a missing
   or repeated checkpoint index fails.
2. A failed capture leaves no screenshots and a capture.json marked FAIL, which validate-images
   refuses.
3. Stale installs of the suite's apps and UI-test runner are removed (and only those) before a
   capture and in deploy.
4. `compare` takes only the records of the current builds (and, for startup, with a clock source),
   unless `--include-all-records`.
"""

from __future__ import annotations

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

import build_rust_ios  # noqa: E402
import cli  # noqa: E402
import compare  # noqa: E402
import deploy_ios  # noqa: E402
import image_compare  # noqa: E402
from test_build_binding import _bound_gate, _pair, _summary  # noqa: E402
from test_gates_and_provenance import GATE_SPEC, _write_shots  # noqa: E402
from test_tooling_fixes import SAME, FakeDeviceTool, _startup_run, fake_exporter, hermetic_capture_kwargs, no_build_summaries  # noqa: E402

RUST_SOURCES = BENCH_ROOT / "rust-ios" / "Sources"
RUNNER = deploy_ios.RUST_UITEST_RUNNER_BUNDLE_ID
APP = deploy_ios.RUST_BUNDLE_ID


def _shots(indices: list[tuple[int, int, int]]) -> dict:
    return {"S09_1x": {"scene": "S09", "density": "1x", "count": 12, "shots": [
        {"expected": e, "reported_before": b, "reported_after": a} for e, b, a in indices
    ]}}


def _names(cps: list[int], scene: str = "S09", density: str = "1x") -> list[str]:
    return [f"{scene}_{density}_CP{cp:02d}.png" for cp in cps]


S09_ONLY = {"S09": {"density": "1x", "checkpoints": 12}}


class TestCheckpointIndices(unittest.TestCase):
    """Bug 1: each screenshot carries the checkpoint index the app reported; gaps and repeats fail."""

    def test_complete_capture_passes(self) -> None:
        ok = _shots([(i, i, i) for i in range(1, 13)])
        self.assertEqual(image_compare.checkpoint_index_problems(S09_ONLY, _names(list(range(1, 13))), ok), [])

    def test_skipped_repeated_or_moving_checkpoints_fail(self) -> None:
        names = _names(list(range(1, 13)))
        # The device flake: CP09 skipped, so the app held 10..12 when shots 9..11 were taken.
        skipped = _shots([(i, i, i) for i in range(1, 9)] + [(9, 10, 10), (10, 11, 11), (11, 12, 12)])
        problems = image_compare.checkpoint_index_problems(S09_ONLY, names[:11], skipped)
        self.assertTrue(any("checkpoint(s) 9 not reported held" in p for p in problems), problems)
        self.assertTrue(any("shot 9 was taken while the app reported 10" in p for p in problems), problems)
        self.assertTrue(any("expected CP01..CP12" in p for p in problems), problems)
        repeated = _shots([(i, i, i) for i in range(1, 12)] + [(12, 11, 11)])
        self.assertTrue(any("11 reported more than once" in p for p in image_compare.checkpoint_index_problems(S09_ONLY, names, repeated)))
        moved = _shots([(i, i, i) for i in range(1, 12)] + [(12, 12, -1)])
        self.assertTrue(any("reported 12 before and -1 after" in p for p in image_compare.checkpoint_index_problems(S09_ONLY, names, moved)))
        self.assertIn("reported no checkpoint indices", image_compare.checkpoint_index_problems(S09_ONLY, names, {})[0])

    def test_export_reads_screenshots_and_indices(self) -> None:
        with tempfile.TemporaryDirectory() as t:
            work, out = Path(t) / "work", Path(t) / "out"
            work.mkdir()
            record = _shots([(1, 1, 1)])["S09_1x"]
            (work / "A.json").write_text(json.dumps(record), encoding="utf-8")
            (work / "B.png").write_bytes(b"png")
            # Names as xcresulttool exports them (seen on the simulator).
            atts = [
                {"suggestedHumanReadableName": "S09_1x_checkpoints_0_00000000-0000-4000-8000-000000000001.json", "exportedFileName": "A.json"},
                {"suggestedHumanReadableName": "S09_1x_CP01_0_00000000-0000-4000-8000-000000000002.png", "exportedFileName": "B.png"},
            ]
            (work / "manifest.json").write_text(json.dumps([{"attachments": atts}]), encoding="utf-8")
            names, indices = image_compare.collect_exported_attachments(work, out)
            self.assertEqual(names, ["S09_1x_CP01.png"])
            self.assertEqual(indices, {"S09_1x": record})
            (work / "manifest.json").write_text(json.dumps([{"attachments": atts + atts[1:]}]), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "two screenshots named S09_1x_CP01.png"):
                image_compare.collect_exported_attachments(work, Path(t) / "out2")

    def test_ui_test_is_anchored_to_the_app_signal(self) -> None:
        ui = (RUST_SOURCES / "BenchUITests" / "CheckpointCaptureUITests.swift").read_text(encoding="utf-8")
        app = (RUST_SOURCES / "BenchApp" / "BenchApp.swift").read_text(encoding="utf-8")
        runner = (RUST_SOURCES / "BenchApp" / "BenchRunner.swift").read_text(encoding="utf-8")
        # No fixed sleeps between shots: only the short poll interval of the signal.
        sleeps = re.findall(r"Thread\.sleep\(forTimeInterval: ([^)]+)\)", ui)
        self.assertEqual(sleeps, ["Self.pollIntervalSeconds"])
        # One identifier on both sides; the fields the app writes are the ones the test parses.
        ident = re.search(r'signalIdentifier = "([^"]+)"', ui).group(1)  # type: ignore[union-attr]
        self.assertIn(f'identifier = "{ident}"', app)
        fmt = re.search(r'"W3D-CP (scene=.*)"\n', runner).group(1)  # type: ignore[union-attr]
        for field in re.findall(r"(\w+)=", fmt):
            self.assertIn(f'fields["{field}"]', ui)
        self.assertIn("after == before", ui)
        # The suite spec's checkpoint counts are the test's.
        spec = cli.load_suite_spec()["visual_equivalence"]["scenes"]
        for scene, entry in spec.items():
            self.assertIn(f'scene: "{scene}", density: "{entry["density"]}", checkpointCount: {entry["checkpoints"]}', ui)

    def test_rust_holds_a_pose_as_unity_captures_it(self) -> None:
        runner = (RUST_SOURCES / "BenchApp" / "BenchRunner.swift").read_text(encoding="utf-8")
        cs = (BENCH_ROOT / "unity" / "Assets" / "Scripts" / "BenchRunner.cs").read_text(encoding="utf-8")
        unity = cs[cs.index('if (_mode == "checkpoints")') : cs.index("ReadPixels")]
        # Unity: two frames, then the end of the third, then ReadPixels. Rust: held after 3 presents.
        self.assertEqual(unity.count("yield return null;"), 2)
        self.assertIn("yield return new WaitForEndOfFrame();", unity)
        self.assertIn("checkpointSettleFrames: UInt64 = 3", runner)
        loop = runner[runner.index("private func runCheckpoints") : runner.index("exportSuccess(", runner.index("private func runCheckpoints"))]
        self.assertLess(loop.index("setCheckpoint(index)"), loop.index('state: "held"'))
        self.assertLess(loop.index("checkpointSettleFrames"), loop.index('state: "held"'))


class _CaptureFixture:
    """A Release build on disk (app, runner, .xctestrun) and its summary."""

    def __init__(self, tmp: Path, sdk: str = "iphoneos") -> None:
        import plistlib

        self.tmp = tmp
        self.derived = tmp / "dd"
        products = self.derived / "Build" / "Products"
        self.app = products / f"Release-{sdk}" / "WGPU3DBench.app"
        self.runner_app = products / f"Release-{sdk}" / f"{deploy_ios.RUST_UITEST_RUNNER_APP}.app"
        for bundle, data in ((self.app, b"release binary"), (self.runner_app, b"runner")):
            bundle.mkdir(parents=True)
            (bundle / bundle.stem).write_bytes(data)
        with (products / f"WGPU3DBench_{sdk}27.2-arm64.xctestrun").open("wb") as fh:
            plistlib.dump({"TestConfigurations": [{"TestTargets": [{"UITargetAppPath": f"__TESTROOT__/Release-{sdk}/WGPU3DBench.app"}]}]}, fh)
        summary = _summary()
        summary["builds"][1]["app_fingerprint"] = build_rust_ios.app_fingerprint(self.app)
        self.summary = tmp / "rust-build-summary.json"
        self.summary.write_text(json.dumps(summary), encoding="utf-8")
        self.fp = build_rust_ios.app_fingerprint(self.app)
        self.runner_fp = build_rust_ios.app_fingerprint(self.runner_app)

    def runner(self, returncode: int = 0, log: list | None = None) -> Any:
        def run(cmd: list[str], check: bool = False) -> subprocess.CompletedProcess:
            if log is not None:
                log.append(("xcodebuild", cmd[1]))
            Path(cmd[cmd.index("-resultBundlePath") + 1]).mkdir(parents=True)
            return subprocess.CompletedProcess(cmd, returncode)

        return run

    def capture(self, out: Path, destination: str = "platform=iOS,id=DEV1", returncode: int = 0, **kw: Any) -> dict:
        args = hermetic_capture_kwargs(self.tmp)
        args.update(kw)
        log = kw.pop("log", None)
        args.pop("log", None)
        return deploy_ios.capture_rust_checkpoints(
            out, destination=destination, derived=self.derived, summary_path=self.summary, runner=self.runner(returncode, log), **args
        )


class TestCaptureDirectory(unittest.TestCase):
    """Bug 2: a failed capture leaves no screenshots and a capture.json that marks the failure."""

    def test_pass_lists_screenshots_with_their_indices(self) -> None:
        with tempfile.TemporaryDirectory() as t:
            fx = _CaptureFixture(Path(t))
            out = Path(t) / "cap"
            rec = fx.capture(out)
            self.assertEqual((rec["status"], rec["problems"]), ("PASS", []))
            self.assertEqual(sorted(p.name for p in (out / "screenshots").iterdir()), ["S02_default_CP01.png", "S02_default_CP02.png"])
            self.assertEqual([(s["checkpoint"], s["reported_checkpoint"]) for s in rec["screenshots"]], [(1, 1), (2, 2)])
            self.assertEqual(rec["screenshots"][0]["sha256"], deploy_ios._sha256_file(out / "screenshots" / "S02_default_CP01.png"))
            self.assertEqual(deploy_ios.load_capture_record(out / "capture.json"), rec)
            self.assertEqual(list(out.glob(".staging-*")), [])
            self.assertTrue((out / "BenchUITests.xcresult").is_dir())
            self.assertEqual(deploy_ios.capture_record_problems(rec, out / "screenshots"), [])

    def test_failed_capture_clears_old_screenshots(self) -> None:
        with tempfile.TemporaryDirectory() as t:
            fx = _CaptureFixture(Path(t))
            out = Path(t) / "cap"
            self.assertEqual(fx.capture(out)["status"], "PASS")
            # The device failure: the UI tests exit 65 (automation mode timed out).
            rec = fx.capture(out, returncode=65, exporter=fake_exporter(names=[]))
            self.assertEqual((rec["status"], rec["returncode"], rec["screenshots"]), ("FAIL", 65, []))
            self.assertIn("the UI tests exited 65", rec["problems"])
            self.assertFalse((out / "screenshots").exists())
            self.assertEqual(json.loads((out / "capture.json").read_text(encoding="utf-8"))["status"], "FAIL")
            # A skipped checkpoint fails the capture too, and its PNGs are not kept.
            skipped = {"S02_default": {"shots": [{"expected": 1, "reported_before": 1, "reported_after": 1}, {"expected": 2, "reported_before": 1, "reported_after": 1}]}}
            rec = fx.capture(out, exporter=fake_exporter(indices=skipped))
            self.assertEqual(rec["status"], "FAIL")
            self.assertTrue(any("checkpoint(s) 2 not reported held" in p for p in rec["problems"]), rec["problems"])
            self.assertFalse((out / "screenshots").exists())
            # No result bundle at all.
            def no_bundle(cmd: list[str], check: bool = False) -> subprocess.CompletedProcess:
                return subprocess.CompletedProcess(cmd, 0)

            rec = deploy_ios.capture_rust_checkpoints(out, destination="d", derived=fx.derived, summary_path=fx.summary, runner=no_bundle, **hermetic_capture_kwargs(Path(t)))
            self.assertIn("the UI tests wrote no result bundle", rec["problems"])

    def test_cli_exit_code(self) -> None:
        with tempfile.TemporaryDirectory() as t:
            fx = _CaptureFixture(Path(t))
            # The in-app capture by default; --method xcuitest the UI-test fallback.
            for method, fn in (([], "capture_rust_checkpoints_in_app"), (["--method", "xcuitest"], "capture_rust_checkpoints")):
                for status, code in (("PASS", 0), ("FAIL", 1)):
                    rec = {"status": status, "problems": [] if status == "PASS" else ["x"], "screenshots": []}
                    with mock.patch.object(deploy_ios, "load_rust_build_info", return_value={"baseline_id": "B1"}), mock.patch.object(
                        deploy_ios, fn, return_value=rec
                    ) as cap, mock.patch.object(cli, "OUT_ROOT", fx.tmp), mock.patch("builtins.print"):
                        args = cli.build_parser().parse_args(["capture-checkpoints", "--baseline", "B1", *method])
                        self.assertEqual(args.func(args), code)
                        self.assertEqual(cap.call_args.kwargs["gate_scenes"], cli.load_suite_spec()["visual_equivalence"]["scenes"])

    def test_validate_images_refuses_a_failed_or_mismatched_capture(self) -> None:
        spec = {"visual_equivalence": dict(GATE_SPEC)}
        colors = {1: (200, 80, 40), 2: (40, 200, 80)}
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            cap = root / "runs" / "checkpoints-b1"
            shots = _write_shots(cap / "screenshots", colors)
            _write_shots(root / "runs" / "checkpoints-u0" / "screenshots", colors)
            builds = root / "builds"
            builds.mkdir()
            (builds / "rust-build-summary.json").write_text(json.dumps(_summary()), encoding="utf-8")
            (builds / "unity-build-summary.json").write_text(json.dumps({"builds": [{"name": "UnityBench", "app_fingerprint": "f" * 64}]}), encoding="utf-8")
            listed = [{"file": p.name, "sha256": deploy_ios._sha256_file(p)} for p in sorted(shots.glob("*.png"))]
            good = {
                "schema": deploy_ios.CAPTURE_RECORD_SCHEMA, "status": "PASS", "problems": [], "returncode": 0, "baseline_id": "B1",
                "method": deploy_ios.CAPTURE_METHOD, "configuration": "Release", "app_fingerprint": "c" * 64, "screenshots": listed,
            }
            cases = [
                (good, 0),
                (dict(good, status="FAIL", problems=["the UI tests exited 65"], returncode=65, screenshots=[]), 2),
                (dict(good, screenshots=listed[:1]), 2),  # a PNG the capture did not take (stale)
                (dict(good, screenshots=listed + [{"file": "S02_default_CP03.png", "sha256": "0"}]), 2),
                (dict(good, screenshots=[dict(listed[0], sha256="0" * 64), listed[1]]), 2),
            ]
            with mock.patch.object(cli, "OUT_ROOT", root), mock.patch.object(cli, "load_suite_spec", return_value=spec), mock.patch.object(
                deploy_ios, "BUILD_SUMMARY_PATH", builds / "rust-build-summary.json"
            ), mock.patch.object(deploy_ios, "UNITY_SUMMARY_PATH", builds / "unity-build-summary.json"), mock.patch("builtins.print"):
                for record, code in cases:
                    (cap / "capture.json").write_text(json.dumps(record), encoding="utf-8")
                    args = cli.build_parser().parse_args(["validate-images", "--baseline", "B1"])
                    self.assertEqual(args.func(args), code, record)
        self.assertIn("exited 65", deploy_ios.capture_record_problems({"returncode": 65}, Path("."))[0])


class TestStaleInstalls(unittest.TestCase):
    """Bug 3: stale installs of the suite's own bundle ids are removed before capture and deploy."""

    def test_only_unknown_or_other_builds_are_removed(self) -> None:
        with tempfile.TemporaryDirectory() as t:
            ledger = Path(t) / "ledger.json"
            tool = FakeDeviceTool({APP, RUNNER})
            deploy_ios.record_installs("device", "DEV1", {APP: "a" * 64}, ledger_path=ledger)
            logs: list[str] = []
            rep = deploy_ios.remove_stale_installs("device", "DEV1", {APP: "a" * 64, RUNNER: "r" * 64}, run=tool, ledger_path=ledger, log=logs.append)
            self.assertEqual(tool.uninstalled, [RUNNER])  # never com.example.other
            self.assertEqual(rep["kept"], [APP])
            self.assertIn("build unknown", rep["removed"][0]["reason"])
            self.assertIn(f"Removed stale install {RUNNER}", logs[0])
            rep = deploy_ios.remove_stale_installs("device", "DEV1", {APP: "b" * 64}, run=tool, ledger_path=ledger, log=logs.append)
            self.assertEqual(rep["removed"], [{"bundle_id": APP, "reason": f"installed build {'a' * 12} is not the current build {'b' * 12}"}])
            self.assertNotIn("DEV1", ledger.read_text(encoding="utf-8"))  # the device is stored as a hash
            with self.assertRaisesRegex(ValueError, "not the suite's bundle ids"):
                deploy_ios.remove_stale_installs("device", "DEV1", {"com.example.other": None}, run=tool, ledger_path=ledger)
            with self.assertRaisesRegex(ValueError, "refusing to uninstall"):
                deploy_ios._uninstall("device", "DEV1", "com.example.other", tool)
            # A listing that cannot be read checks nothing and removes nothing.
            broken = mock.Mock(return_value=subprocess.CompletedProcess([], 1, "", "no device"))
            self.assertFalse(deploy_ios.remove_stale_installs("device", "DEV1", {APP: None}, run=broken, ledger_path=ledger, log=logs.append)["checked"])

    def test_destinations(self) -> None:
        self.assertEqual(deploy_ios.install_target("platform=iOS,id=ABC"), ("device", "ABC"))
        self.assertEqual(deploy_ios.install_target("platform=iOS Simulator,id=XYZ"), ("simulator", "XYZ"))
        self.assertIsNone(deploy_ios.install_target("platform=iOS Simulator,name=iPhone 18 Pro"))
        self.assertIsNone(deploy_ios.install_target(None))

    def test_capture_removes_a_stale_runner_first(self) -> None:
        with tempfile.TemporaryDirectory() as t:
            fx = _CaptureFixture(Path(t))
            tool = FakeDeviceTool({RUNNER})
            order: list[tuple[str, str]] = []
            orig = tool.__call__

            def tracked(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess:
                if "uninstall" in cmd:
                    order.append(("uninstall", cmd[-1]))
                return orig(cmd, **kw)

            with mock.patch("builtins.print"):
                rec = fx.capture(Path(t) / "cap", device_tool=tracked, log=order)
            self.assertEqual(order, [("uninstall", RUNNER), ("xcodebuild", "test-without-building")])
            self.assertEqual([r["bundle_id"] for r in rec["stale_installs"]["removed"]], [RUNNER])
            self.assertNotIn("DEV1", json.dumps(rec))
            # After a passing capture both are this build: nothing is removed next time.
            tool2 = FakeDeviceTool({APP, RUNNER})
            rec = fx.capture(Path(t) / "cap", device_tool=tool2)
            self.assertEqual((tool2.uninstalled, sorted(rec["stale_installs"]["kept"])), ([], sorted([APP, RUNNER])))
            # After a failed one their state is unknown: both are removed next time.
            fx.capture(Path(t) / "cap", returncode=65, device_tool=FakeDeviceTool({APP, RUNNER}))
            tool3 = FakeDeviceTool({APP, RUNNER})
            with mock.patch("builtins.print"):
                fx.capture(Path(t) / "cap", device_tool=tool3)
            self.assertEqual(sorted(tool3.uninstalled), sorted([APP, RUNNER]))

    def test_simulator_uses_simctl(self) -> None:
        with tempfile.TemporaryDirectory() as t:
            fx = _CaptureFixture(Path(t), sdk="iphonesimulator")
            tool = FakeDeviceTool({RUNNER})
            with mock.patch("builtins.print"):
                rec = fx.capture(Path(t) / "cap", destination="platform=iOS Simulator,id=SIM1", device_tool=tool, sdk="iphonesimulator")
            self.assertEqual(rec["stale_installs"]["target"], "simulator")
            self.assertIn(["xcrun", "simctl", "uninstall", "SIM1", RUNNER], tool.calls)
            self.assertFalse(any("devicectl" in c for cmd in tool.calls for c in cmd))

    def test_deploy_removes_stale_runner_and_installs_over_the_app(self) -> None:
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            fx = _CaptureFixture(root)
            products = root / "builds" / "DerivedData" / "Build" / "Products" / "Release-iphoneos"
            products.parent.mkdir(parents=True)
            fx.app.parent.rename(products)
            summary = json.loads(fx.summary.read_text(encoding="utf-8"))
            tool = FakeDeviceTool({RUNNER, APP})
            ledger = root / "ledger.json"
            with mock.patch.object(cli, "OUT_ROOT", root), mock.patch.object(deploy_ios, "load_rust_build_info", return_value=summary), mock.patch.object(
                deploy_ios, "discover_available_device_udid", return_value="DEV1"
            ), mock.patch.object(deploy_ios, "INSTALL_LEDGER_PATH", ledger), mock.patch.object(deploy_ios.subprocess, "run", side_effect=tool), mock.patch(
                "builtins.print"
            ):
                args = cli.build_parser().parse_args(["deploy", "--engine", "rust", "--scheme", "WGPU3DBench"])
                self.assertEqual(args.func(args), 0)
                # Neither is known to be this build: the stale runner is removed, the app is
                # installed over in place, never uninstalled (that broke launch trust on device).
                self.assertEqual(tool.uninstalled, [RUNNER])
                self.assertIn(["xcrun", "devicectl", "device", "install", "app", "--device", "DEV1", str(products / "WGPU3DBench.app")], tool.calls)
                entries = next(iter(json.loads(ledger.read_text(encoding="utf-8"))["targets"].values()))
                self.assertEqual(entries[APP]["app_fingerprint"], fx.fp)
                # Deployed again: the app is known now; nothing is removed.
                tool.installed, tool.uninstalled = {APP}, []
                self.assertEqual(args.func(args), 0)
                self.assertEqual(tool.uninstalled, [])

    def test_unity_deploy_installs_over_an_unlisted_app(self) -> None:
        """An app installed from another checkout (not in the ledger) is installed over, not
        uninstalled first; explicit stale-install cleanup still uninstalls it."""
        bench = deploy_ios.UNITY_BUNDLE_ID
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            app = root / "UnityBench.app"
            app.mkdir()
            (app / "Info.plist").write_text("x", encoding="utf-8")
            ledger = root / "ledger.json"
            tool = FakeDeviceTool({bench})
            with mock.patch.object(deploy_ios, "built_unity_variants", return_value=["forward"]), mock.patch.object(
                deploy_ios, "discover_unity_app", side_effect=lambda shell, variant=None: None if shell else app
            ), mock.patch.object(deploy_ios, "discover_available_device_udid", return_value="DEV1"), mock.patch.object(
                deploy_ios, "INSTALL_LEDGER_PATH", ledger
            ), mock.patch.object(deploy_ios, "UNITY_SUMMARY_PATH", root / "none.json"), mock.patch.object(
                deploy_ios.subprocess, "run", side_effect=tool
            ), mock.patch("builtins.print"):
                args = cli.build_parser().parse_args(["deploy", "--engine", "unity", "--scheme", "UnityBench"])
                self.assertEqual(args.func(args), 0)
            self.assertEqual(tool.uninstalled, [])
            self.assertIn(["xcrun", "devicectl", "device", "install", "app", "--device", "DEV1", str(app)], tool.calls)
            entries = next(iter(json.loads(ledger.read_text(encoding="utf-8"))["targets"].values()))
            self.assertEqual(entries[bench]["app_fingerprint"], deploy_ios.app_fingerprint(app))
            # The report says it was installed over, and why.
            rep = deploy_ios.remove_stale_installs("device", "DEV1", {bench: "0" * 64}, run=FakeDeviceTool({bench}), ledger_path=ledger, log=lambda m: None, reinstall={bench})
            self.assertEqual((rep["removed"], [x["bundle_id"] for x in rep["replaced"]]), ([], [bench]))
            # Without `reinstall` (capture's cleanup) the unlisted install is still uninstalled.
            cleanup = FakeDeviceTool({bench})
            rep = deploy_ios.remove_stale_installs("device", "DEV1", {bench: "0" * 64}, run=cleanup, ledger_path=ledger, log=lambda m: None)
            self.assertEqual(cleanup.uninstalled, [bench])



def _current_summaries(root: Path) -> Any:
    """Build summaries whose apps are the synthetic runs' builds (Rust c*64, Unity f*64)."""
    (root / "rust.json").write_text(json.dumps(_summary()), encoding="utf-8")
    (root / "unity.json").write_text(json.dumps({"builds": [{"name": "UnityBench", "app_fingerprint": "f" * 64}]}), encoding="utf-8")
    stack = __import__("contextlib").ExitStack()
    stack.enter_context(mock.patch.object(deploy_ios, "BUILD_SUMMARY_PATH", root / "rust.json"))
    stack.enter_context(mock.patch.object(deploy_ios, "UNITY_SUMMARY_PATH", root / "unity.json"))
    return stack


def _old_build(run: dict) -> dict:
    run = json.loads(json.dumps(run))
    run["run_id"] += "-old"
    if run["engine"] == "rust":
        run["build"]["app_fingerprint"] = "0" * 64
        run["engine_version"] = "older"
    else:
        run["build"]["build_id"] = "1" * 64
        run["engine_version"] = "older"
    return run


class TestCompareRecordFilter(unittest.TestCase):
    """Bug 4: compare takes the current builds' records only, and says what it excluded."""

    def test_filter(self) -> None:
        r, u = _pair()
        old_r, old_u = _old_build(r[0]), _old_build(u[0])
        legacy = json.loads(json.dumps(r[0]))
        legacy["run_id"] = "legacy"
        del legacy["build"]
        builds = {"rust": {"WGPU3DBench": "c" * 64}, "unity": {"UnityBench": "f" * 64}}
        kept, rep = compare.filter_current_records(r + u + [old_r, old_u, legacy], builds)
        self.assertEqual([k["run_id"] for k in kept], ["r0", "u0"])
        self.assertEqual((rep["considered"], rep["kept"], rep["excluded"]), (5, 2, 3))
        self.assertEqual(rep["excluded_by_reason"], {
            "rust: record names no app fingerprint (predates build binding)": 1,
            "rust: record of another build than the current WGPU3DBench": 1,
            "unity: record of another build than the current UnityBench": 1,
        })
        # An engine without a summary is not filtered by build.
        kept, rep = compare.filter_current_records(r + u + [old_r], {"rust": None, "unity": builds["unity"]})
        self.assertEqual((len(kept), rep["unfiltered_engines"]), (3, ["rust"]))
        # Startup: records without a clock source are excluded.
        s = [_startup_run("r0", "rust", SAME, 500.0), _startup_run("r1", "rust", None, 900.0), _startup_run("u0", "unity", SAME, 20.0)]
        kept, rep = compare.filter_current_records(s, builds, startup=True)
        self.assertEqual([k["run_id"] for k in kept], ["r0", "u0"])
        self.assertIn("rust: no startup clock source (predates the common process-start clock)", rep["excluded_by_reason"])

    def _write(self, root: Path, runs: list[dict]) -> None:
        for rec in runs:
            rec = dict(rec, baseline_id="B1" if rec["engine"] == "rust" else "U0")
            d = root / "runs" / rec["run_id"]
            d.mkdir(parents=True)
            (d / "measurements.json").write_text(json.dumps(rec), encoding="utf-8")

    def test_cli_render_compare_ignores_old_builds(self) -> None:
        r, u = _pair()
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            self._write(root, r + u + [_old_build(r[0]), _old_build(u[0])])
            gate = _bound_gate(r[0], u[0])
            with mock.patch.object(cli, "OUT_ROOT", root), _current_summaries(root), mock.patch.object(
                image_compare, "load_visual_gate", return_value=gate
            ), mock.patch("builtins.print"):
                args = cli.build_parser().parse_args(["compare", "--scene", "S02", "--baseline", "B1"])
                self.assertEqual(args.func(args), 0)
                comp = json.loads((root / "comparisons" / "compare-S02.json").read_text(encoding="utf-8"))
                self.assertIn(comp["status"], {"PASS", "PROVISIONAL"})
                self.assertEqual((comp["record_filter"]["kept"], comp["record_filter"]["excluded"]), (2, 2))
                self.assertEqual(comp["rust_run_ids"], ["r0"])
                # All records: the old builds make it INVALID, as before the filter.
                args = cli.build_parser().parse_args(["compare", "--scene", "S02", "--baseline", "B1", "--include-all-records"])
                self.assertEqual(args.func(args), 1)
                comp = json.loads((root / "comparisons" / "compare-S02.json").read_text(encoding="utf-8"))
                self.assertEqual(comp["status"], "INVALID")
                self.assertFalse(comp["record_filter"]["applied"])

    def test_unity_current_build_is_per_scene_renderer(self) -> None:
        """The Forward+ build (built last) is current for S07 16/64 only; S09 keeps the Forward one."""
        fwd, plus = "f" * 64, "9" * 64
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            (root / "unity.json").write_text(json.dumps({"builds": [
                {"name": "UnityBench", "app_fingerprint": fwd},  # no variant: Forward (older summary)
                {"name": "UnityBench", "renderer_variant": "forward_plus", "app_fingerprint": plus},
            ]}), encoding="utf-8")
            with mock.patch.object(deploy_ios, "BUILD_SUMMARY_PATH", root / "none.json"), mock.patch.object(deploy_ios, "UNITY_SUMMARY_PATH", root / "unity.json"):
                builds = cli.current_build_fingerprints()
        self.assertEqual(builds["unity"], {"UnityBench": fwd, "UnityBench[forward_plus]": plus})

        def unity(run_id: str, scene: str, density: str, variant: str, fp: str) -> dict:
            run = json.loads(json.dumps(_pair(1, scene=scene, density=density)[1][0]))
            run["run_id"] = run_id
            run["build"].update(build_id=fp, renderer_variant=variant)
            return run

        s09 = unity("s09", "S09", "1x", "forward", fwd)
        s07 = unity("s07", "S07", "16", "forward_plus", plus)
        s07_old = unity("s07-old", "S07", "64", "forward_plus", "1" * 64)
        s07_fwd = unity("s07-fwd", "S07", "16", "forward", fwd)  # the wrong renderer, current Forward app
        kept, rep = compare.filter_current_records([s09, s07, s07_old, s07_fwd], builds)
        self.assertEqual([k["run_id"] for k in kept], ["s09", "s07", "s07-fwd"])
        self.assertEqual((rep["considered"], rep["kept"], rep["excluded"]), (4, 3, 1))
        self.assertEqual(rep["excluded_by_reason"], {"unity: record of another build than the current UnityBench[forward_plus]": 1})
        self.assertEqual(rep["current_builds"]["unity"], builds["unity"])
        # The wrong-renderer record is kept so that compare refuses it for the renderer, as it
        # does with --include-all-records.
        r, _ = _pair(1, scene="S07", density="16")
        comp = compare.compare_paired_runs(r, [s07_fwd], visual_gate=_bound_gate(r[0], s07_fwd))
        self.assertEqual(comp["status"], "INVALID")
        self.assertTrue(any("requires forward_plus" in why for why in comp["invalid_reasons"]))

    def test_cli_s09_compare_not_blocked_by_the_forward_plus_build(self) -> None:
        r, u = _pair(scene="S09", density="1x")
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            self._write(root, r + u)
            gate = _bound_gate(r[0], u[0])
            with mock.patch.object(cli, "OUT_ROOT", root), _current_summaries(root), mock.patch.object(
                image_compare, "load_visual_gate", return_value=gate
            ), mock.patch("builtins.print"):
                (root / "unity.json").write_text(json.dumps({"builds": [
                    {"name": "UnityBench", "renderer_variant": "forward", "app_fingerprint": "f" * 64},
                    {"name": "UnityBench", "renderer_variant": "forward_plus", "app_fingerprint": "9" * 64},
                ]}), encoding="utf-8")
                args = cli.build_parser().parse_args(["compare", "--scene", "S09", "--density", "1x", "--baseline", "B1"])
                self.assertEqual(args.func(args), 0)
                comp = json.loads((root / "comparisons" / "compare-S09-1x.json").read_text(encoding="utf-8"))
                self.assertIn(comp["status"], {"PASS", "PROVISIONAL"})
                self.assertEqual((comp["record_filter"]["kept"], comp["record_filter"]["excluded"]), (2, 0))
                self.assertEqual(comp["unity_run_ids"], ["u0"])

    def test_cli_startup_compare_ignores_clockless_records(self) -> None:
        runs = [_startup_run("r0", "rust", SAME, 500.0), _startup_run("r-old", "rust", None, 900.0), _startup_run("u0", "unity", SAME, 20.0)]
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            self._write(root, runs)
            gate = _bound_gate(runs[0], runs[2], density="1x")
            with mock.patch.object(cli, "OUT_ROOT", root), no_build_summaries(root), mock.patch.object(
                image_compare, "load_visual_gate", return_value=gate
            ), mock.patch("builtins.print") as printed:
                args = cli.build_parser().parse_args(["compare", "--scene", "S09", "--density", "1x", "--kind", "startup"])
                self.assertEqual(args.func(args), 0)
                comp = json.loads((root / "comparisons" / "compare-startup-S09-1x.json").read_text(encoding="utf-8"))
                self.assertEqual(comp["rust_run_ids"], ["r0"])
                self.assertEqual(comp["record_filter"]["excluded"], 1)
                out = " ".join(str(c.args[0]) for c in printed.call_args_list if c.args)
                self.assertIn("Excluded 1 of 3 records", out)
                args = cli.build_parser().parse_args(["compare", "--scene", "S09", "--density", "1x", "--kind", "startup", "--include-all-records"])
                self.assertEqual(args.func(args), 1)


if __name__ == "__main__":
    unittest.main()
