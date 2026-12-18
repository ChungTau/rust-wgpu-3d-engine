"""CLI and import facade for iOS benchmark deployment and collection."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import plistlib
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPTS_DIR / "analysis") not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR / "analysis"))
if str(SCRIPTS_DIR / "capture") not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR / "capture"))
if str(SCRIPTS_DIR / "build") not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR / "build"))

from build_rust_ios import BUILD_SUMMARY_PATH, app_fingerprint, discover_available_device_udid  # noqa: E402
from compare import SCHEMA_VERSION  # noqa: E402
from image_compare import (  # noqa: E402
    CAPTURE_KIND_IN_APP,
    RUST_CAPTURE_IN_APP,
    RUST_CAPTURE_XCUITEST,
    capture_method_kind,
    checkpoint_index_problems,
    export_xcresult_capture,
)
from parse_xctrace import parse_metal_trace, parse_time_profile  # noqa: E402
import unity_variants  # noqa: E402
from stats import analyze_frame_intervals  # noqa: E402


# Keep both the standalone script and the module imported by benchmark/CLI clients.
if __package__:
    from ._deployment import (
        build_info as _build_info,
        capture_records as _capture_records,
        checkpoints as _checkpoints,
        collection as _collection,
        installation as _installation,
        launch as _launch,
        ledger as _ledger,
        measurement as _measurement,
        paths as _paths,
    )
else:
    from _deployment import (
        build_info as _build_info,
        capture_records as _capture_records,
        checkpoints as _checkpoints,
        collection as _collection,
        installation as _installation,
        launch as _launch,
        ledger as _ledger,
        measurement as _measurement,
        paths as _paths,
    )

# Keep the original module-level API, including the names patched by callers.
RUST_BENCH_APP = _build_info.RUST_BENCH_APP
RUST_SHELL_APP = _build_info.RUST_SHELL_APP
UNITY_SUMMARY_PATH = _build_info.UNITY_SUMMARY_PATH
UNITY_BUILD_CONFIGURATION = _build_info.UNITY_BUILD_CONFIGURATION
UNITY_DEFAULT_ENGINE_VERSION = _build_info.UNITY_DEFAULT_ENGINE_VERSION
VERIFIED_XCFRAMEWORK = _build_info.VERIFIED_XCFRAMEWORK
_bundle_process_name = _build_info._bundle_process_name
app_bundle_identifier = _build_info.app_bundle_identifier
built_unity_variants = _build_info.built_unity_variants
bundle_id_mismatch = _build_info.bundle_id_mismatch
discover_unity_app = _build_info.discover_unity_app
load_rust_build_info = _build_info.load_rust_build_info
rust_app_fingerprint = _build_info.rust_app_fingerprint
rust_app_mismatch = _build_info.rust_app_mismatch
rust_build_info = _build_info.rust_build_info
rust_engine_version = _build_info.rust_engine_version
unity_bench_bundle_id = _build_info.unity_bench_bundle_id
unity_build_info = _build_info.unity_build_info
unity_summary_entry = _build_info.unity_summary_entry
CAPTURE_RECORD_SCHEMA = _capture_records.CAPTURE_RECORD_SCHEMA
_sha256_file = _capture_records._sha256_file
capture_record_problems = _capture_records.capture_record_problems
clear_capture_dir = _capture_records.clear_capture_dir
in_app_shot_problems = _capture_records.in_app_shot_problems
load_capture_record = _capture_records.load_capture_record
IN_APP_CAPTURE_DWELL_S = _checkpoints.IN_APP_CAPTURE_DWELL_S
IN_APP_CAPTURE_TIMEOUT_S = _checkpoints.IN_APP_CAPTURE_TIMEOUT_S
_done_payload = _checkpoints._done_payload
capture_rust_checkpoints = _checkpoints.capture_rust_checkpoints
capture_rust_checkpoints_in_app = _checkpoints.capture_rust_checkpoints_in_app
xctestrun_ui_target = _checkpoints.xctestrun_ui_target
IDLE_QUIET_WINDOWS = _collection.IDLE_QUIET_WINDOWS
RUST_IDLE_SUITE_S = _collection.RUST_IDLE_SUITE_S
_find_key = _collection._find_key
_pull_run_dir = _collection._pull_run_dir
cpu_time_per_frame = _collection.cpu_time_per_frame
idle_trace_disagreement = _collection.idle_trace_disagreement
idle_trace_metrics = _collection.idle_trace_metrics
parse_device_details = _collection.parse_device_details
read_device_facts = _collection.read_device_facts
_bundle_identifiers = _installation._bundle_identifiers
_install_app = _installation._install_app
_uninstall = _installation._uninstall
deploy_app = _installation.deploy_app
install_target = _installation.install_target
installed_bundle_ids = _installation.installed_bundle_ids
remove_stale_installs = _installation.remove_stale_installs
DONE_MARKER = _launch.DONE_MARKER
LAUNCH_BACKOFF_S = _launch.LAUNCH_BACKOFF_S
LAUNCH_MAX_ATTEMPTS = _launch.LAUNCH_MAX_ATTEMPTS
TRANSIENT_LAUNCH_ERRORS = _launch.TRANSIENT_LAUNCH_ERRORS
_ERROR_CODE_RE = _launch._ERROR_CODE_RE
_launch_with_console = _launch._launch_with_console
classify_launch_failure = _launch.classify_launch_failure
launch_with_retry = _launch.launch_with_retry
parse_launch_errors = _launch.parse_launch_errors
INSTALL_LEDGER_PATH = _ledger.INSTALL_LEDGER_PATH
INSTALL_LEDGER_SCHEMA = _ledger.INSTALL_LEDGER_SCHEMA
_ledger_key = _ledger._ledger_key
_write_install_ledger = _ledger._write_install_ledger
load_install_ledger = _ledger.load_install_ledger
record_installs = _ledger.record_installs
UNKNOWN_CLOCK = _measurement.UNKNOWN_CLOCK
_run_device = _measurement._run_device
make_run_id = _measurement.make_run_id
record_exit_code = _measurement.record_exit_code
run_rust_device = _measurement.run_rust_device
run_unity_device = _measurement.run_unity_device
BENCH_ROOT = _paths.BENCH_ROOT
BUILDS_DIR = _paths.BUILDS_DIR
MANIFESTS_DIR = _paths.MANIFESTS_DIR
OUT_ROOT = _paths.OUT_ROOT
REPO_ROOT = _paths.REPO_ROOT
RUNS_DIR = _paths.RUNS_DIR

RUST_BUNDLE_ID = "com.wgpu3d.bench.phase0.rust"
SHELL_BUNDLE_ID = "com.wgpu3d.bench.phase0.shell"
# The Forward app's; each renderer variant's is in the suite spec (unity_variants.bundle_id) and
# in the Unity build summary (`builds[].bundle_id`).
UNITY_BUNDLE_ID = unity_variants.bundle_id(unity_variants.FORWARD)
UNITY_SHELL_BUNDLE_ID = "com.wgpu3d.bench.phase0.unity.shell"

RUST_UITEST_RUNNER_APP = "WGPU3DBenchUITests-Runner"
RUST_UITEST_RUNNER_BUNDLE_ID = f"{RUST_BUNDLE_ID}.uitests.xctrunner"
OWN_BUNDLE_IDS = frozenset(
    {RUST_BUNDLE_ID, SHELL_BUNDLE_ID, UNITY_SHELL_BUNDLE_ID, RUST_UITEST_RUNNER_BUNDLE_ID} | unity_variants.all_bundle_ids()
)

# The default: the app reads back the drawable it rendered each checkpoint into, as Unity reads
# its back buffer (`capture_rust_checkpoints_in_app`). The UI tests' whole-screen screenshots
# (`capture_rust_checkpoints`) are a fallback for diagnosis: they also show system overlays, and a
# gate refuses to compare them with Unity's back buffer (image_compare.capture_kind_problems).
IN_APP_CAPTURE_METHOD = RUST_CAPTURE_IN_APP
XCUITEST_CAPTURE_METHOD = RUST_CAPTURE_XCUITEST
CAPTURE_METHOD = IN_APP_CAPTURE_METHOD


def main() -> int:
    parser = argparse.ArgumentParser(description="Run iOS benchmark app on connected physical device.")
    parser.add_argument("--engine", choices=["rust", "unity"], default="rust")
    parser.add_argument("--scene", default="S09")
    parser.add_argument("--density", default="1x")
    parser.add_argument("--mode", default="bench")
    parser.add_argument("--target-fps", type=int, default=60)
    parser.add_argument("--msaa", type=int, default=4)
    parser.add_argument("--warmup", type=float, default=2.0)
    parser.add_argument("--settle", type=float, default=1.0)
    parser.add_argument("--measure", type=float, default=6.0)
    parser.add_argument("--metal-trace", action="store_true")
    parser.add_argument("--time-profiler", action="store_true")
    args = parser.parse_args()
    fn = run_unity_device if args.engine == "unity" else run_rust_device
    rec = fn(
        scenario=args.scene,
        density=args.density,
        mode=args.mode,
        target_fps=args.target_fps,
        msaa=args.msaa,
        warmup_s=args.warmup,
        settle_s=args.settle,
        measure_s=args.measure,
        with_metal_trace=args.metal_trace,
        with_time_profiler=args.time_profiler,
    )
    print(json.dumps(rec, indent=2))
    return record_exit_code([rec])



if __name__ == "__main__":
    module_name = __spec__.name if __spec__ is not None else "deploy_ios"
    sys.modules[module_name] = sys.modules[__name__]
    raise SystemExit(main())
