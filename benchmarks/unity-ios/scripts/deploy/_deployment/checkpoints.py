"""Capture Rust checkpoint screenshots in the app or through UI tests."""

from __future__ import annotations

import json
import os
import plistlib
import shutil
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ._compat import facade
from .capture_records import publish_screenshots
from .launch import device_launch_command
from .paths import BUILDS_DIR


# Rust checkpoint screenshots, captured by the measured Release app. `benchmark build rust-ios`
# builds the WGPU3DBench scheme for testing in Release (app + UI-test runner + .xctestrun); this
# runs the UI tests without building against that app, after checking that it is the app the build
# summary records, and writes a capture record the visual-equivalence gate binds to.
#
# The capture directory is cleared first, the UI tests write into a staging directory, and the
# screenshots are moved into `screenshots/` only if the capture passed: the tests exited 0, the app
# did not change, every gated checkpoint has exactly one screenshot and the app reported each one
# held while it was taken (`image_compare.checkpoint_index_problems`). A failed capture leaves no
# screenshots and a `capture.json` with status FAIL, which `validate-images` refuses.


def xctestrun_ui_target(xctestrun: Path) -> str | None:
    """The app the UI tests of an .xctestrun drive (`UITargetAppPath`, or `TestHostPath`)."""
    try:
        with xctestrun.open("rb") as fh:
            plist = plistlib.load(fh)
    except (OSError, plistlib.InvalidFileException):
        return None
    targets: list[dict[str, Any]] = []
    for cfg in plist.get("TestConfigurations") or []:
        targets.extend(t for t in cfg.get("TestTargets") or [] if isinstance(t, dict))
    targets.extend(v for k, v in plist.items() if isinstance(v, dict) and k != "__xctestrun_metadata__")
    for t in targets:
        path = t.get("UITargetAppPath") or t.get("TestHostPath")
        if path:
            return str(path)
    return None


def _verified_capture_app(
    derived: Path, configuration: str, sdk: str, summary_path: Path | None
) -> tuple[Path, dict[str, Any], str]:
    api = facade()
    summary = api.load_rust_build_info(summary_path or api.BUILD_SUMMARY_PATH)
    expected = api.rust_app_fingerprint(summary, api.RUST_BENCH_APP)
    app_path = derived / "Build" / "Products" / f"{configuration}-{sdk}" / f"{api.RUST_BENCH_APP}.app"
    if expected is None:
        raise RuntimeError("the Rust build summary records no app fingerprint (it predates them); rebuild with `benchmark build rust-ios`")
    before = api.app_fingerprint(app_path)
    if before != expected:
        raise RuntimeError(
            f"{app_path.name} ({configuration}-{sdk}) is not the app the build summary records "
            f"({(before or 'missing')[:12]} vs {expected[:12]}); rebuild with `benchmark build rust-ios`"
        )
    return app_path, summary, before


def capture_rust_checkpoints(
    out_dir: Path,
    destination: str | None = None,
    derived: Path = BUILDS_DIR / "DerivedData",
    configuration: str = "Release",
    sdk: str = "iphoneos",
    summary_path: Path | None = None,
    runner: Any = subprocess.run,
    gate_scenes: dict[str, Any] | None = None,
    exporter: Any = None,
    device_tool: Any = None,
    ledger_path: Path | None = None,
) -> dict[str, Any]:
    """Fallback capture (`capture-checkpoints --method xcuitest`): run CheckpointCaptureUITests
    against the Release app of the current Rust build and write `out_dir/capture.json` (also
    returned) and, if the capture passed, `out_dir/screenshots`. Its screenshots are of the whole
    screen (`method_kind` screen): the gate refuses to compare them with Unity's back buffer.

    Raises RuntimeError, before touching `out_dir` or running anything, if the app on disk is not
    the one the build summary records or the .xctestrun drives another app. Otherwise the previous
    capture is cleared, stale installs of the app and runner are removed (`remove_stale_installs`),
    and the record says PASS or FAIL (`problems`). `app_fingerprint` is None if the app changed
    while the tests ran. `gate_scenes` is `visual_equivalence.scenes` of the suite spec; `exporter`
    (default `image_compare.export_xcresult_capture`) exports the screenshots and the checkpoint
    indices the app reported."""
    api = facade()
    app_path, summary, before = _verified_capture_app(derived, configuration, sdk, summary_path)
    products = derived / "Build" / "Products"
    runner_app = products / f"{configuration}-{sdk}" / f"{api.RUST_UITEST_RUNNER_APP}.app"
    runs = sorted(products.glob(f"{api.RUST_BENCH_APP}_{sdk}*.xctestrun"), key=lambda q: q.stat().st_mtime)
    if not runs:
        raise RuntimeError(f"no {api.RUST_BENCH_APP}_{sdk}*.xctestrun in {products}: the build predates building for testing; rebuild")
    xctestrun = runs[-1]
    ui_target = api.xctestrun_ui_target(xctestrun) or ""
    if not ui_target.endswith(f"{configuration}-{sdk}/{api.RUST_BENCH_APP}.app"):
        raise RuntimeError(f"{xctestrun.name} drives {ui_target or 'an unknown app'}, not the {configuration} {api.RUST_BENCH_APP}.app")
    if destination is None:
        udid = api.discover_available_device_udid()
        if not udid:
            raise RuntimeError("No available paired physical iOS device found via devicectl.")
        destination = f"platform=iOS,id={udid}"

    out_dir.mkdir(parents=True, exist_ok=True)
    api.clear_capture_dir(out_dir)
    staging = out_dir / f".staging-{uuid.uuid4().hex[:8]}"
    staging.mkdir()
    xcresult = out_dir / "BenchUITests.xcresult"
    runner_fp = api.app_fingerprint(runner_app)
    target = api.install_target(destination)
    if target is not None:
        stale = api.remove_stale_installs(
            target[0], target[1], {api.RUST_BUNDLE_ID: before, api.RUST_UITEST_RUNNER_BUNDLE_ID: runner_fp}, run=device_tool, ledger_path=ledger_path
        )
    else:
        stale = {"target": None, "checked": False, "removed": [], "kept": [], "failed": []}
        print("WARNING: the destination names no device id; stale installs not checked", file=sys.stderr)

    started = datetime.now(timezone.utc).isoformat()
    proc = runner(
        ["xcodebuild", "test-without-building", "-xctestrun", str(xctestrun), "-destination", destination, "-resultBundlePath", str(staging / xcresult.name)],
        check=False,
    )
    returncode = getattr(proc, "returncode", None)
    after = api.app_fingerprint(app_path)
    if target is not None:
        # The tests installed this build's app and runner; after a failure their state is unknown.
        ok = returncode == 0
        api.record_installs(target[0], target[1], {api.RUST_BUNDLE_ID: before if ok else None, api.RUST_UITEST_RUNNER_BUNDLE_ID: runner_fp if ok else None}, ledger_path=ledger_path)

    problems: list[str] = []
    if returncode != 0:
        problems.append(f"the UI tests exited {returncode}")
    if after != before:
        problems.append("the app under test changed while the UI tests ran")
    names: list[str] = []
    indices: dict[str, Any] = {}
    staged_shots = staging / "screenshots"
    if (staging / xcresult.name).exists():
        try:
            names, indices = (exporter or api.export_xcresult_capture)(staging / xcresult.name, staged_shots, staging / "export")
        except (RuntimeError, OSError, json.JSONDecodeError) as exc:
            problems.append(f"cannot export the result bundle: {exc}")
        os.replace(staging / xcresult.name, xcresult)
    else:
        problems.append("the UI tests wrote no result bundle")
    scenes = gate_scenes or {}
    expected_count = sum(int(e["checkpoints"]) for e in scenes.values())
    if not problems:
        problems.extend(api.checkpoint_index_problems(scenes, names, indices))
        if len(names) != expected_count:
            problems.append(f"{len(names)} screenshots exported, expected {expected_count}")

    def rel(path: Path) -> str:
        return str(path.relative_to(api.REPO_ROOT)) if path.is_relative_to(api.REPO_ROOT) else path.name

    shots = publish_screenshots(staged_shots, out_dir / "screenshots", names, indices) if not problems else []
    shutil.rmtree(staging, ignore_errors=True)
    record = {
        "schema": api.CAPTURE_RECORD_SCHEMA,
        "status": "PASS" if not problems else "FAIL",
        "problems": problems,
        "method": api.XCUITEST_CAPTURE_METHOD,
        "method_kind": api.capture_method_kind(api.XCUITEST_CAPTURE_METHOD),
        "configuration": configuration,
        "sdk": sdk,
        "app": api.RUST_BENCH_APP,
        "bundle_id": api.RUST_BUNDLE_ID,
        # The app under test, checked before and after the tests; None if it changed meanwhile.
        "app_fingerprint": after if after == before else None,
        "app_fingerprint_before": before,
        "app_fingerprint_after": after,
        "runner_fingerprint": runner_fp,
        "baseline_id": summary.get("baseline_id"),
        "git_sha": (summary.get("git") or {}).get("sha"),
        "xctestrun": rel(xctestrun),
        "xcresult": rel(xcresult),
        "destination_platform": destination.split(",")[0],
        "started_utc": started,
        "returncode": returncode,
        "stale_installs": stale,
        "expected_screenshots": expected_count,
        # Each screenshot with the checkpoint the app reported held while it was taken; empty
        # unless the capture passed.
        "screenshots": shots,
    }
    (out_dir / "capture.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


# In-app capture. The app (`--mode checkpoints --capture-frames`) steps through the checkpoints
# like Unity's: it applies a pose, waits until 3 frames were presented with it, then reads back the
# drawable the engine rendered the next frame into (a native Metal hook blits it into a buffer;
# BenchApp/DrawableCapture.swift) and writes `bench-runs/<run id>/screenshots/<scene>_<density>_CPnn.png`
# in its container, with a record of every shot in its DONE payload (`checkpoint_capture`). Nothing
# outside the app's own frame is in the image: no status bar, home indicator or system overlay.

IN_APP_CAPTURE_DWELL_S = 0.25  # as Unity's checkpoint dwell (capped at 0.25 s in BenchRunner.cs)
IN_APP_CAPTURE_TIMEOUT_S = 180.0


def _done_payload(text: str) -> dict[str, Any]:
    api = facade()
    for line in text.splitlines():
        if api.DONE_MARKER in line:
            try:
                payload = json.loads(line.split(api.DONE_MARKER, 1)[1].strip())
            except json.JSONDecodeError:
                continue
            if isinstance(payload, dict):
                return payload
    return {}


def capture_rust_checkpoints_in_app(
    out_dir: Path,
    destination: str | None = None,
    derived: Path = BUILDS_DIR / "DerivedData",
    configuration: str = "Release",
    sdk: str = "iphoneos",
    summary_path: Path | None = None,
    gate_scenes: dict[str, Any] | None = None,
    device_tool: Any = None,
    launcher: Any = None,
    ledger_path: Path | None = None,
    dwell_s: float = IN_APP_CAPTURE_DWELL_S,
    timeout_s: float = IN_APP_CAPTURE_TIMEOUT_S,
) -> dict[str, Any]:
    """Capture the gated checkpoints in the Release app of the current Rust build, from its own
    rendered frames, and write `out_dir/capture.json` (also returned) and, if the capture passed,
    `out_dir/screenshots` (same layout and checks as `capture_rust_checkpoints`).

    RuntimeError, before touching `out_dir`, if the app on disk is not the build summary's. Then
    the previous capture is cleared, a stale install is removed and this app installed, and for
    each gated scene the app is launched with `--mode checkpoints --capture-frames`; its PNGs and
    record are pulled from its container. The capture passes only if every launch reported PASS,
    every gated checkpoint has exactly one PNG taken while the app held it
    (`checkpoint_index_problems`), the PNGs are the bytes the app recorded, and the app did not
    change meanwhile. `device_tool` runs devicectl/simctl; `launcher` is `_launch_with_console`."""
    api = facade()
    app_path, summary, before = _verified_capture_app(derived, configuration, sdk, summary_path)
    if destination is None:
        if sdk != "iphoneos":
            raise RuntimeError("a simulator capture needs --destination 'platform=iOS Simulator,id=<simulator UDID>'")
        udid = api.discover_available_device_udid()
        if not udid:
            raise RuntimeError("No available paired physical iOS device found via devicectl.")
        destination = f"platform=iOS,id={udid}"
    target = api.install_target(destination)
    if target is None:
        raise RuntimeError(f"the destination {destination.split(',')[0]} names no device id; the in-app capture launches the app itself and needs one")
    kind, udid = target
    run = device_tool or subprocess.run
    launch = launcher or api._launch_with_console

    out_dir.mkdir(parents=True, exist_ok=True)
    api.clear_capture_dir(out_dir)
    staging = out_dir / f".staging-{uuid.uuid4().hex[:8]}"
    staged_shots = staging / "screenshots"
    staged_shots.mkdir(parents=True)
    started = datetime.now(timezone.utc).isoformat()
    problems: list[str] = []
    stale = api.remove_stale_installs(kind, udid, {api.RUST_BUNDLE_ID: before}, run=run, ledger_path=ledger_path)
    if api.RUST_BUNDLE_ID not in stale.get("kept", []):
        try:
            api._install_app(kind, udid, app_path, run)
            api.record_installs(kind, udid, {api.RUST_BUNDLE_ID: before}, ledger_path=ledger_path)
        except RuntimeError as exc:
            problems.append(str(exc))

    scenes = gate_scenes or {}
    names: list[str] = []
    indices: dict[str, Any] = {}
    launches: list[dict[str, Any]] = []
    frame_info: dict[str, Any] = {}
    for scene, entry in ([] if problems else sorted(scenes.items())):
        density = str(entry["density"])
        run_id = f"checkpoints-{scene}-{density}-{uuid.uuid4().hex[:6]}"
        args = [
            "--scene", scene, "--density", density, "--mode", "checkpoints", "--capture-frames",
            "--checkpoint-dwell", str(dwell_s), "--run-id", run_id,
        ]
        if kind == "simulator":
            cmd = ["xcrun", "simctl", "launch", "--console-pty", "--terminate-running-process", udid, api.RUST_BUNDLE_ID, *args]
            output, returncode = launch(cmd, timeout_s)
            attempts = [{"attempt": 1, "returncode": returncode, "outcome": "launched" if api.DONE_MARKER in output else "failed"}]
            run(["xcrun", "simctl", "terminate", udid, api.RUST_BUNDLE_ID], capture_output=True, text=True, check=False)
        else:
            cmd = device_launch_command(udid, api.RUST_BUNDLE_ID, args)
            output, attempts = api.launch_with_retry(cmd, timeout_s, log_dir=staging / "logs", launcher=launch)
        pulled = staging / run_id
        api._pull_run_dir(kind, udid, run_id, pulled, run)
        payload = {}
        if (pulled / "measurements.json").is_file():
            try:
                payload = json.loads((pulled / "measurements.json").read_text(encoding="utf-8-sig"))
            except json.JSONDecodeError:
                payload = {}
        payload = payload or api._done_payload(output)
        capture = (payload.get("metrics") or {}).get("checkpoint_capture") if payload else None
        launches.append({"scene": scene, "density": density, "run_id": run_id, "status": payload.get("status", "NO_PAYLOAD"), "launch_attempts": attempts})
        if payload.get("status") != "PASS":
            why = "; ".join(str(e) for e in payload.get("errors") or []) or "no DONE payload"
            problems.append(f"{scene} {density}: the app reported {payload.get('status', 'nothing')} ({why})")
            continue
        problems.extend(api.in_app_shot_problems(scene, density, capture, pulled / "screenshots"))
        for png in sorted((pulled / "screenshots").glob(f"{scene}_{density}_CP*.png")):
            shutil.copyfile(png, staged_shots / png.name)
            names.append(png.name)
        shots = [s for s in (capture or {}).get("shots") or [] if isinstance(s, dict)]
        indices[f"{scene}_{density}"] = {
            "scene": scene, "density": density, "count": int(entry["checkpoints"]),
            "shots": [{k: s.get(k) for k in ("expected", "reported_before", "reported_after")} for s in shots],
        }
        frame_info[f"{scene}_{density}"] = {
            k: (capture or {}).get(k) for k in ("pixel_format", "framebuffer_only_overridden", "completion_evidence")
        } | {"shots": [{k: s.get(k) for k in ("file", "checkpoint", "frame_index", "width", "height", "presented_at_request", "presented_at_capture")} for s in shots]}
    after = api.app_fingerprint(app_path)
    if after != before:
        problems.append("the app under test changed while the checkpoints were captured")
    expected_count = sum(int(e["checkpoints"]) for e in scenes.values())
    names = sorted(names)
    if not problems:
        problems.extend(api.checkpoint_index_problems(scenes, names, indices))
        if len(names) != expected_count:
            problems.append(f"{len(names)} screenshots captured, expected {expected_count}")

    shots_out = publish_screenshots(staged_shots, out_dir / "screenshots", names, indices) if not problems else []
    shutil.rmtree(staging, ignore_errors=True)
    record = {
        "schema": api.CAPTURE_RECORD_SCHEMA,
        "status": "PASS" if not problems else "FAIL",
        "problems": problems,
        "method": api.IN_APP_CAPTURE_METHOD,
        "method_kind": api.CAPTURE_KIND_IN_APP,
        "configuration": configuration,
        "sdk": sdk,
        "app": api.RUST_BENCH_APP,
        "bundle_id": api.RUST_BUNDLE_ID,
        "app_fingerprint": after if after == before else None,
        "app_fingerprint_before": before,
        "app_fingerprint_after": after,
        "runner_fingerprint": None,
        "baseline_id": summary.get("baseline_id"),
        "git_sha": (summary.get("git") or {}).get("sha"),
        "destination_platform": destination.split(",")[0],
        "started_utc": started,
        "returncode": 0 if not problems else 1,
        "stale_installs": stale,
        "launches": launches,
        "frames": frame_info,
        "expected_screenshots": expected_count,
        "screenshots": shots_out,
    }
    (out_dir / "capture.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record
