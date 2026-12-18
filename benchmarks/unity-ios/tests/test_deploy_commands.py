"""Check deployment commands and artifact contracts using only local fake runners."""

import hashlib
import json
import plistlib
import subprocess
import sys
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "deploy"))

import deploy_ios


TARGET = "OFFLINE-FIXTURE"
DESTINATION = f"platform=iOS,id={TARGET}"
RUST_APP = "com.wgpu3d.bench.phase0.rust"
RUST_RUNNER = f"{RUST_APP}.uitests.xctrunner"
UNITY_FORWARD = "com.wgpu3d.bench.phase0.unity"
UNITY_FORWARD_PLUS = f"{UNITY_FORWARD}.fplus"
FOREIGN_APP = "com.example.unrelated"

DEVICE = ["xcrun", "devicectl", "device"]
OPTIONS = {"capture_output": True, "text": True, "check": False}
SCENE_ARGS = ["--scene", "S07", "--density", "16"]
SHOT = "S07_16_CP01.png"
SHOT_BYTES = b"synthetic screenshot"
GATE_SCENES = {"S07": {"density": "16", "checkpoints": 1}}
REPORTED_CHECKPOINT = {"expected": 1, "reported_before": 1, "reported_after": 1}


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data), encoding="utf-8")


def make_app(path: Path, bundle_id: str) -> Path:
    path.mkdir(parents=True)
    (path / "Info.plist").write_bytes(plistlib.dumps({"CFBundleIdentifier": bundle_id}))
    return path


class DeploymentCommandTests(unittest.TestCase):
    def setUp(self):
        self.contexts = ExitStack()
        self.addCleanup(self.contexts.close)
        folder = self.contexts.enter_context(tempfile.TemporaryDirectory())
        self.root = Path(folder)
        self.ledger = self.root / "installs.json"
        self.contexts.enter_context(mock.patch("subprocess.Popen", side_effect=AssertionError("external commands are forbidden")))
        self.contexts.enter_context(mock.patch("deploy_ios.discover_available_device_udid", side_effect=AssertionError("unexpected discovery")))
        self.contexts.enter_context(mock.patch("sys.stderr"))
        self.commands = mock.Mock()
        self.tool = self.commands.tool
        self.output = self.root / "capture"
        self.staging = self.output / ".staging-abcdef12"

    def record(self, cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 0, "", "")

    def list_apps(self, cmd, installed):
        output = Path(cmd[-1])
        self.assertEqual(output.name, "apps.json")
        write_json(output, {"result": {"apps": [{"bundleIdentifier": bid} for bid in installed]}})
        return self.record(cmd)

    def make_rust_build(self):
        derived = self.root / "DerivedData"
        products = derived / "Build" / "Products"
        release = products / "Release-iphoneos"
        app = make_app(release / "WGPU3DBench.app", RUST_APP)
        runner = make_app(release / "WGPU3DBenchUITests-Runner.app", RUST_RUNNER)
        summary = self.root / "rust-build-summary.json"
        write_json(summary, {
            "baseline_id": "fixture",
            "git": {"sha": "c" * 40},
            "xcframework": {"profile": "fixture"},
            "builds": [{"scheme": "WGPU3DBench", "app_fingerprint": deploy_ios.app_fingerprint(app)}],
        })
        xctestrun = products / "WGPU3DBench_iphoneos-fixture.xctestrun"
        xctestrun.write_bytes(plistlib.dumps({
            "TestConfigurations": [{"TestTargets": [{
                "UITargetAppPath": "__TESTROOT__/Release-iphoneos/WGPU3DBench.app",
            }]}],
        }))
        return derived, app, runner, summary, xctestrun

    def test_forward_plus_install_replaces_in_place_and_binds_ledger(self):
        app = make_app(self.root / "UnityBench.app", UNITY_FORWARD_PLUS)

        def run(cmd, **kwargs):
            if cmd[:5] == DEVICE + ["info", "apps"]:
                return self.list_apps(cmd, [UNITY_FORWARD_PLUS, UNITY_FORWARD, FOREIGN_APP])
            return self.record(cmd)

        self.tool.side_effect = run
        report = deploy_ios.deploy_app(app, TARGET, UNITY_FORWARD_PLUS, run=self.tool, ledger_path=self.ledger)
        self.assertEqual(self.commands.mock_calls, [
            mock.call.tool(DEVICE + ["info", "apps", "--device", TARGET, "--json-output", mock.ANY], **OPTIONS),
            mock.call.tool(DEVICE + ["install", "app", "--device", TARGET, str(app)], check=True),
        ])
        self.assertEqual(report["removed"], [])
        self.assertEqual([item["bundle_id"] for item in report["replaced"]], [UNITY_FORWARD_PLUS])
        ledger_raw = self.ledger.read_text(encoding="utf-8")
        self.assertNotIn(TARGET, ledger_raw)
        (entries,) = json.loads(ledger_raw)["targets"].values()
        self.assertEqual(set(entries), {UNITY_FORWARD_PLUS})
        self.assertEqual(entries[UNITY_FORWARD_PLUS]["app_fingerprint"], deploy_ios.app_fingerprint(app))

    def test_bundle_mismatch_and_foreign_uninstall_refuse_before_tool_access(self):
        app = make_app(self.root / "UnityBench.app", UNITY_FORWARD)
        with self.assertRaisesRegex(RuntimeError, "another renderer variant's app"):
            deploy_ios.deploy_app(app, TARGET, UNITY_FORWARD_PLUS, run=self.tool, ledger_path=self.ledger)
        with self.assertRaisesRegex(ValueError, "not the suite's bundle ids"):
            deploy_ios.remove_stale_installs("device", TARGET, {FOREIGN_APP: None}, run=self.tool, ledger_path=self.ledger)
        with self.assertRaisesRegex(ValueError, "refusing to uninstall"):
            deploy_ios._uninstall("device", TARGET, FOREIGN_APP, self.tool)
        self.assertEqual(self.commands.mock_calls, [])
        self.assertFalse(self.ledger.exists())

    def test_benchmark_launch_copy_and_device_details_keep_run_provenance(self):
        run_dir = self.root / "benchmark-fixture"
        container = run_dir / "device_container"
        manifest = self.root / "manifests" / "S07_16"
        manifest.mkdir(parents=True)
        write_json(manifest / "manifest.json", {"asset_hashes": {
            "manifest_content_sha256": "a" * 64,
            "payloads": {"scene": "b" * 64},
        }})
        launch = self.commands.launch
        launch.return_value = (deploy_ios.DONE_MARKER + '{"status": "FAIL"}\n', 0)

        def run(cmd, **kwargs):
            if cmd[:5] == DEVICE + ["copy", "from"]:
                nested = Path(cmd[-1]) / run_dir.name
                nested.mkdir()
                write_json(nested / "measurements.json", {
                    "status": "PASS", "metrics": {"delivered_fps": 47},
                    "startup_clock": {"source": "fixture-clock"},
                })
                (nested / SHOT).write_bytes(SHOT_BYTES)
                (nested / "frames.csv").write_text("frame,time,interval\n1,0,16.5\n", encoding="utf-8")
            elif cmd[:5] == DEVICE + ["info", "details"]:
                output = Path(cmd[-1])
                self.assertEqual(output.name, "details.json")
                write_json(output, {"result": {"marketingName": "Synthetic Phone", "productType": "Fixture1,1", "osVersionNumber": "0"}})
            return self.record(cmd)

        self.tool.side_effect = run
        self.contexts.enter_context(mock.patch("deploy_ios.RUNS_DIR", self.root))
        self.contexts.enter_context(mock.patch("deploy_ios.MANIFESTS_DIR", manifest.parent))
        self.contexts.enter_context(mock.patch("deploy_ios.make_run_id", return_value=run_dir.name))
        self.contexts.enter_context(mock.patch("deploy_ios._launch_with_console", launch))
        self.contexts.enter_context(mock.patch("deploy_ios.subprocess.run", self.tool))
        record = deploy_ios._run_device(
            engine="rust", baseline_id="fixture", engine_version="fixture-build", build_configuration="Release",
            bundle_id=RUST_APP, process_name="Fixture", scenario="S07", density="16", mode="startup", udid=TARGET,
        )
        self.assertEqual(self.commands.mock_calls, [
            mock.call.launch(
                DEVICE + ["process", "launch", "--terminate-existing", "--console", "--device", TARGET, RUST_APP]
                + SCENE_ARGS + ["--mode", "startup", "--target-fps", "60", "--msaa", "4", "--warmup", "2.0",
                                "--settle", "1.0", "--measure", "6.0", "--checkpoint-dwell", "0.2",
                                "--run-id", run_dir.name, "--baseline-id", "fixture", "--multi-engine-idle"],
                54,
            ),
            mock.call.tool(
                DEVICE + ["copy", "from", "--device", TARGET, "--domain-type", "appDataContainer",
                          "--domain-identifier", RUST_APP, "--source", f"Documents/bench-runs/{run_dir.name}",
                          "--destination", str(container)],
                **OPTIONS,
            ),
            mock.call.tool(DEVICE + ["info", "details", "--device", TARGET, "--json-output", mock.ANY], **OPTIONS),
        ])
        self.assertEqual(record["status"], "PASS")
        self.assertEqual(record["metrics"]["delivered_fps"], 47)
        self.assertEqual(record["startup_clock"], {"source": "fixture-clock"})
        self.assertEqual(record["device"]["product_type"], "Fixture1,1")
        self.assertEqual(record["scene_manifest_hash"], "a" * 64)
        self.assertEqual(json.loads((run_dir / "measurements.json").read_text(encoding="utf-8")), record)
        self.assertEqual((run_dir / "screenshots" / SHOT).read_bytes(), SHOT_BYTES)
        self.assertTrue((run_dir / "frames.csv").is_file())

    def test_in_app_capture_installs_launches_and_pulls_the_matching_build(self):
        derived, app, _, summary, _ = self.make_rust_build()
        run_id = "checkpoints-S07-16-abcdef"
        pulled = self.staging / run_id
        self.contexts.enter_context(mock.patch("deploy_ios.uuid.uuid4", return_value=mock.Mock(hex="abcdef123456")))
        launch = self.commands.launch
        launch.return_value = ("", 0)

        def run(cmd, **kwargs):
            if cmd[:5] == DEVICE + ["info", "apps"]:
                return self.list_apps(cmd, [FOREIGN_APP])
            if cmd[:5] == DEVICE + ["copy", "from"]:
                shots = Path(cmd[-1]) / "screenshots"
                shots.mkdir()
                (shots / SHOT).write_bytes(SHOT_BYTES)
                write_json(shots.parent / "measurements.json", {
                    "status": "PASS", "metrics": {"checkpoint_capture": {
                        "method": deploy_ios.IN_APP_CAPTURE_METHOD,
                        "shots": [dict(REPORTED_CHECKPOINT, file=SHOT, sha256=hashlib.sha256(SHOT_BYTES).hexdigest())],
                    }},
                })
            return self.record(cmd)

        self.tool.side_effect = run
        record = deploy_ios.capture_rust_checkpoints_in_app(
            self.output, destination=DESTINATION, derived=derived, summary_path=summary, gate_scenes=GATE_SCENES,
            device_tool=self.tool, launcher=launch, ledger_path=self.ledger,
        )
        self.assertEqual(self.commands.mock_calls, [
            mock.call.tool(DEVICE + ["info", "apps", "--device", TARGET, "--json-output", mock.ANY], **OPTIONS),
            mock.call.tool(DEVICE + ["install", "app", "--device", TARGET, str(app)], **OPTIONS),
            mock.call.launch(
                DEVICE + ["process", "launch", "--terminate-existing", "--console", "--device", TARGET, RUST_APP]
                + SCENE_ARGS + ["--mode", "checkpoints", "--capture-frames", "--checkpoint-dwell", "0.25", "--run-id", run_id],
                180.0,
            ),
            mock.call.tool(
                DEVICE + ["copy", "from", "--device", TARGET, "--domain-type", "appDataContainer",
                          "--domain-identifier", RUST_APP, "--source", f"Documents/bench-runs/{run_id}",
                          "--destination", str(pulled)],
                **OPTIONS,
            ),
        ])
        self.assertEqual(record["status"], "PASS")
        self.assertEqual(record["app_fingerprint"], deploy_ios.app_fingerprint(app))
        self.assertEqual(record["screenshots"][0]["reported_checkpoint"], 1)
        self.assertEqual(deploy_ios.capture_record_problems(record, self.output / "screenshots"), [])
        self.assertEqual(deploy_ios.load_capture_record(self.output / "capture.json"), record)
        self.assertFalse(self.staging.exists())

    def test_xcuitest_capture_removes_only_stale_runner_and_uses_release_xctestrun(self):
        derived, app, runner_app, summary, xctestrun = self.make_rust_build()
        self.contexts.enter_context(mock.patch("deploy_ios.uuid.uuid4", return_value=mock.Mock(hex="abcdef123456")))
        deploy_ios.record_installs("device", TARGET, {
            RUST_APP: deploy_ios.app_fingerprint(app), RUST_RUNNER: "a" * 64,
        }, ledger_path=self.ledger)
        staged_result = self.staging / "BenchUITests.xcresult"

        def run(cmd, **kwargs):
            if cmd[:5] == DEVICE + ["info", "apps"]:
                return self.list_apps(cmd, [RUST_APP, RUST_RUNNER, FOREIGN_APP])
            return self.record(cmd)

        def run_ui_tests(cmd, **kwargs):
            Path(cmd[-1]).mkdir()
            return self.record(cmd)

        def export(bundle, shots, work_dir):
            shots.mkdir()
            (shots / SHOT).write_bytes(SHOT_BYTES)
            return [SHOT], {"S07_16": {"shots": [REPORTED_CHECKPOINT]}}

        self.tool.side_effect = run
        self.commands.xcuitest.side_effect = run_ui_tests
        self.commands.export.side_effect = export
        record = deploy_ios.capture_rust_checkpoints(
            self.output, destination=DESTINATION, derived=derived, summary_path=summary, gate_scenes=GATE_SCENES,
            device_tool=self.tool, runner=self.commands.xcuitest, exporter=self.commands.export, ledger_path=self.ledger,
        )
        self.assertEqual(self.commands.mock_calls, [
            mock.call.tool(DEVICE + ["info", "apps", "--device", TARGET, "--json-output", mock.ANY], **OPTIONS),
            mock.call.tool(DEVICE + ["uninstall", "app", "--device", TARGET, RUST_RUNNER], **OPTIONS),
            mock.call.xcuitest(
                ["xcodebuild", "test-without-building", "-xctestrun", str(xctestrun), "-destination", DESTINATION,
                 "-resultBundlePath", str(staged_result)], check=False,
            ),
            mock.call.export(staged_result, self.staging / "screenshots", self.staging / "export"),
        ])
        self.assertEqual(record["status"], "PASS")
        self.assertEqual(record["runner_fingerprint"], deploy_ios.app_fingerprint(runner_app))
        self.assertEqual(record["stale_installs"]["kept"], [RUST_APP])
        self.assertTrue((self.output / "BenchUITests.xcresult").is_dir())
        self.assertFalse(self.staging.exists())

    def test_both_captures_refuse_changed_fingerprint_before_any_side_effect(self):
        derived, app, _, summary, _ = self.make_rust_build()
        (app / "unexpected-change").write_bytes(b"changed")
        self.output.mkdir()
        previous = self.output / "capture.json"
        previous.write_text("previous capture", encoding="utf-8")
        capture_options = dict(destination=DESTINATION, derived=derived, summary_path=summary,
                               device_tool=self.tool, ledger_path=self.ledger)
        for capture, runner in (
            (deploy_ios.capture_rust_checkpoints, {"runner": self.commands.xcuitest}),
            (deploy_ios.capture_rust_checkpoints_in_app, {"launcher": self.commands.launch}),
        ):
            with self.subTest(method=capture.__name__):
                with self.assertRaisesRegex(RuntimeError, "is not the app the build summary records"):
                    capture(self.output, **capture_options, **runner)
        self.assertEqual(self.commands.mock_calls, [])
        self.assertEqual(previous.read_text(encoding="utf-8"), "previous capture")
        self.assertFalse(self.ledger.exists())


if __name__ == "__main__":
    unittest.main()
