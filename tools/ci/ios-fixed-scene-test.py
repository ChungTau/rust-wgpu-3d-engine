#!/usr/bin/env python3
"""Offline fixtures for ios-fixed-scene.py; no simulator calls."""

import copy
from pathlib import Path
import plistlib
import runpy
import tempfile
import unittest

runner = runpy.run_path(str(Path(__file__).with_name("ios-fixed-scene.py")))
TOKEN = "A8A45B1E-643A-4223-8D38-B98423BFB9E1"


def record_fixture():
    def sample(frames, ticks, buffers, host_time):
        diagnostics = dict.fromkeys(runner["ZERO_COUNTERS"], 0)
        diagnostics.update(devices=1, halt="none", buffersCreated=buffers, buffersCommitted=buffers,
                           buffersScheduled=buffers, buffersCompleted=buffers)
        render = dict.fromkeys(runner["OFF_PASSES"], 0)
        render.update(frameCPUMicrosecondsP50=900, frameCPUMicrosecondsP95=950,
                      frameGPUMicrosecondsP50=1200, frameGPUMicrosecondsP95=1300)
        return {
            "status": {"state": "running", "halt": "none", "live": True, "drawableUnavailable": False,
                       "surface": 1, "presented": frames, "lastPresentNanoseconds": host_time - 50},
            "diagnostics": diagnostics,
            "stats": {"sampleCount": 4, "framesDropped": 0, "errorsQueued": 0, "drawCalls": 8,
                      "triangles": 1000, "instances": 72, "nodesDrawn": 13, "commandsApplied": 55,
                      "framesEncoded": frames, "uploadBytesTotal": frames * 32},
            "features": 0, "renderStats": render,
            "native": {"ready": 1, "encoded": frames, "dropped": 0, "width": 1000, "height": 2000,
                       "sizeChanges": 1, "tileShaders": False, "tileEncoded": 0},
            "tick": {"index": ticks, "displaySeconds": host_time / 1000, "hostNanoseconds": host_time},
        }

    return {
        "schemaVersion": 1, "runID": TOKEN, "status": "PASS",
        "workload": "ios-demo-initial-pose-v1", "requestedRefreshHz": 60, "prewarm": "enabled",
        "abi": 1, "library": "fixture", "timingRingCapacity": 128, "cpuSamples": 128,
        "timingUnit": "microseconds", "gpuClock": "unknown", "gpuProvisional": True,
        "gpuSampleCounts": {"accepted": None, "metal": None, "handlerSpan": None},
        "stableDrainPolls": 5, "drainPollNanoseconds": 50_000_000,
        "startedHostNanoseconds": 1001, "reachedTargetHostNanoseconds": 1900,
        "drainedHostNanoseconds": 2001, "steadyPresentations": 256, "steadyTicks": 272,
        "activeTicks": 256, "steadyUploadBytes": 8192, "steadyCommitted": 512, "steadyCompleted": 512,
        "warm": sample(192, 204, 384, 1000), "steady": sample(448, 476, 896, 2000),
    }


class RecordTest(unittest.TestCase):
    def test_accepts_drained_workload(self):
        runner["validate_record"](record_fixture(), TOKEN)

    def test_rejects_incomplete_or_mixed_evidence(self):
        baseline = record_fixture()
        for path, value in (
            (("runID",), "stale"),
            (("status",), "FAIL"),
            (("steadyPresentations",), 255),
            (("warm", "status", "presented"), 191),
            (("steady", "diagnostics", "framesInFlight"), 1),
            (("steady", "diagnostics", "createdAfterClose"), None),
            (("steady", "diagnostics", "buffersScheduled"), 895),
            (("steady", "diagnostics", "buffersCompleted"), 895),
            (("steady", "renderStats", "frameGPUMicrosecondsP95"), 0),
            (("steady", "tick", "hostNanoseconds"), 1000),
            (("steady", "stats", "drawCalls"), 7),
            (("steady", "native", "sizeChanges"), 2),
            (("steady", "stats", "commandsApplied"), 56),
            (("gpuSampleCounts", "metal"), 128),
            (("gpuClock",), "Metal"),
        ):
            with self.subTest(path=path):
                changed = copy.deepcopy(baseline)
                field = changed
                for key in path[:-1]:
                    field = field[key]
                if value is None:
                    del field[path[-1]]
                else:
                    field[path[-1]] = value
                with self.assertRaises(ValueError):
                    runner["validate_record"](changed, TOKEN)


class AppIdentityTest(unittest.TestCase):
    def test_checks_bundle_and_linked_build_provenance(self):
        with tempfile.TemporaryDirectory() as root:
            app = Path(root) / "WGPU3DDemo.app"
            app.mkdir()
            plist = {
                "CFBundleIdentifier": runner["BUNDLE_ID"], "CFBundleExecutable": "WGPU3DDemo",
                "CFBundleSupportedPlatforms": ["iPhoneSimulator"], "DTPlatformName": "iphonesimulator",
            }
            (app / "Info.plist").write_bytes(plistlib.dumps(plist))
            (app / "WGPU3DDemo").write_bytes(b"launcher without Rust")
            engine = app / "WGPU3DDemo.debug.dylib"
            fingerprint = "a" * 64
            markers = b"\0".join(f"w3d-source-fingerprint:{crate}={fingerprint};".encode()
                                 for crate in sorted(runner["ENGINE_CRATES"]))
            engine.write_bytes(markers)
            identity = runner["app_identity"](app)
            self.assertEqual(identity["engineSourceSHA256"], fingerprint)
            self.assertIn(engine.name, identity["binariesSHA256"])
            engine.write_bytes(markers.replace(b"a" * 64, b"b" * 64, 1))
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                runner["app_identity"](app)
            plist["CFBundleSupportedPlatforms"] = ["iPhoneOS"]
            (app / "Info.plist").write_bytes(plistlib.dumps(plist))
            with self.assertRaisesRegex(ValueError, "iOS Simulator product"):
                runner["app_identity"](app)


if __name__ == "__main__":
    unittest.main()
