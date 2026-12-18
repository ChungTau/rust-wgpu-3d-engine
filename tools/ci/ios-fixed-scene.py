#!/usr/bin/env python3
"""Collect one fixed-scene run from an already built WGPU3DDemo simulator app."""

import argparse
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import plistlib
import re
import subprocess
import sys
import time
import uuid


BUNDLE_ID = "org.example.wgpu3d.demo"
ENGINE_CRATES = {"engine-core", "engine-ffi", "engine-ios", "engine-render"}
WORKLOAD_SOURCES = ("DemoApp.swift", "DemoScene.swift", "FixedScene.swift", "NativeOverlay.swift")
ZERO_COUNTERS = (
    "admissionsRefused", "buffersErrored", "commitsAfterClose", "commitsOutsideSections",
    "createdAfterClose", "deviceLosses", "epochsClosedOut", "forwarded", "framesDropped",
    "framesInFlight", "handlerFailures", "handlersAfterLetGo", "missingReason", "surfacesDropped",
    "surfacesDroppedWithError", "surfacesRetained", "unseen",
)
OFF_PASSES = (
    "ambientOcclusionPasses", "lightTiles", "localLights", "nodesLODCulled", "nodesLODReduced",
    "occlusionCulledDraws", "occlusionTestedInstances", "prepassDrawCalls", "transparencyDrawCalls",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def count(record, key, minimum=0):
    value = record.get(key)
    require(type(value) is int and value >= minimum, f"invalid or missing {key}")
    return value


def validate_record(record, token):
    require(record["schemaVersion"] == 1 and record["runID"] == token,
            "unexpected schema or run ID")
    require(record["status"] == "PASS", f"app failed: {record.get('reason', 'missing reason')}")
    require(record["workload"] == "ios-demo-initial-pose-v1" and record["requestedRefreshHz"] == 60
            and record["prewarm"] == "enabled", "unexpected workload or runtime settings")
    require(record["abi"] == 1 and isinstance(record["library"], str) and record["library"],
            "missing library or ABI provenance")
    require(record["timingRingCapacity"] == record["cpuSamples"] == 128
            and record["timingUnit"] == "microseconds"
            and record["gpuClock"] == "unknown" and record["gpuProvisional"] is True
            and record["gpuSampleCounts"] == {"accepted": None, "metal": None, "handlerSpan": None},
            "missing timing window or clock provenance")
    count(record, "stableDrainPolls", 5)
    count(record, "drainPollNanoseconds", 50_000_000)
    started = count(record, "startedHostNanoseconds", 1)
    reached = count(record, "reachedTargetHostNanoseconds", started + 1)
    count(record, "drainedHostNanoseconds", reached + 1)

    for name in ("warm", "steady"):
        sample = record[name]
        status, diagnostics, stats = (sample[key] for key in ("status", "diagnostics", "stats"))
        render, native, tick = (sample[key] for key in ("renderStats", "native", "tick"))
        require(status["state"] == "running" and status["halt"] == diagnostics["halt"] == "none"
                and status["live"] is True and status["drawableUnavailable"] is False,
                f"{name}: surface was unavailable")
        count(status, "surface", 1)
        count(status, "presented", 192)
        count(status, "lastPresentNanoseconds", 1)
        count(diagnostics, "buffersCreated", count(diagnostics, "buffersCommitted", 1))
        require(diagnostics["devices"] == 1
                and all(count(diagnostics, key) == 0 for key in ZERO_COUNTERS)
                and count(diagnostics, "buffersScheduled", 1) == diagnostics["buffersCommitted"]
                and count(diagnostics, "buffersCompleted", 1) == diagnostics["buffersCommitted"],
                f"{name}: missing drain evidence or nonzero lifecycle error")
        require(stats["sampleCount"] == 4 and count(stats, "framesDropped") == 0
                and count(stats, "errorsQueued") == 0 and count(sample, "features") == 0
                and all(count(render, key) == 0 for key in OFF_PASSES),
                f"{name}: unexpected renderer settings or error")
        require(native.get("error") is None and native["ready"] == 1 and count(native, "dropped") == 0,
                f"{name}: native overlay failed")
        for key in ("encoded", "width", "height", "sizeChanges"):
            count(native, key, 1)
        for key in ("drawCalls", "triangles", "instances", "nodesDrawn", "commandsApplied", "framesEncoded"):
            count(stats, key, 1)
        count(stats, "uploadBytesTotal")
        count(tick, "index", 1)
        count(tick, "hostNanoseconds", 1)
        require(math.isfinite(tick["displaySeconds"]) and tick["displaySeconds"] > 0,
                f"{name}: invalid display timestamp")
        for clock in ("CPU", "GPU"):
            prefix = f"frame{clock}Microseconds"
            count(render, prefix + "P95", count(render, prefix + "P50", 1))

    warm, steady = record["warm"], record["steady"]
    frames = steady["status"]["presented"] - warm["status"]["presented"]
    ticks = steady["tick"]["index"] - warm["tick"]["index"]
    diagnostics_warm, diagnostics_steady = warm["diagnostics"], steady["diagnostics"]
    committed = diagnostics_steady["buffersCommitted"] - diagnostics_warm["buffersCommitted"]
    completed = diagnostics_steady["buffersCompleted"] - diagnostics_warm["buffersCompleted"]
    require(count(record, "steadyPresentations", 256) == frames
            and count(record, "steadyTicks", frames) == ticks
            and count(record, "activeTicks", 256) <= ticks
            and count(record, "steadyUploadBytes")
                == steady["stats"]["uploadBytesTotal"] - warm["stats"]["uploadBytesTotal"]
            and count(record, "steadyCommitted", frames) == committed
            and count(record, "steadyCompleted", committed) == completed == committed
            and diagnostics_steady["buffersCreated"] >= diagnostics_warm["buffersCreated"]
            and steady["native"]["encoded"] - warm["native"]["encoded"] == frames
            and steady["stats"]["framesEncoded"] - warm["stats"]["framesEncoded"] == frames,
            "missing steady-state draws, ticks, or buffer completion deltas")
    require(warm["status"]["surface"] == steady["status"]["surface"]
            and warm["status"]["lastPresentNanoseconds"] <= started
            < steady["status"]["lastPresentNanoseconds"] <= record["drainedHostNanoseconds"]
            and warm["tick"]["hostNanoseconds"] <= started
            < steady["tick"]["hostNanoseconds"] <= record["drainedHostNanoseconds"]
            and steady["tick"]["displaySeconds"] > warm["tick"]["displaySeconds"],
            "surface or monotonic clock changed unexpectedly")
    for group, keys in (
        ("stats", ("drawCalls", "triangles", "instances", "nodesDrawn", "commandsApplied")),
        ("native", ("width", "height", "sizeChanges", "tileShaders", "tileEncoded")),
    ):
        require(all(warm[group][key] == steady[group][key] for key in keys),
                f"{group}: workload changed after warmup")
    require(steady["native"]["tileShaders"] is False and steady["native"]["tileEncoded"] == 0,
            "expected simulator native overlay without tile shaders")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def hash_tree(paths, root):
    files = {}
    for path in sorted(paths):
        name = path.relative_to(root).as_posix()
        if path.is_symlink():
            files[name] = "symlink:" + os.readlink(path)
        elif path.is_file():
            files[name] = sha256(path)
    encoded = json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def app_identity(app):
    require(app.name == "WGPU3DDemo.app" and app.is_dir(), "expected a built WGPU3DDemo.app")
    plist = app / "Info.plist"
    with plist.open("rb") as handle:
        info = plistlib.load(handle)
    require(info["CFBundleIdentifier"] == BUNDLE_ID
            and info["CFBundleExecutable"] == "WGPU3DDemo"
            and info["CFBundleSupportedPlatforms"] == ["iPhoneSimulator"]
            and info["DTPlatformName"] == "iphonesimulator",
            "app is not the WGPU3DDemo iOS Simulator product")
    binaries = [app / "WGPU3DDemo", *sorted(app.glob("*.dylib"))]
    markers = {
        match for binary in binaries
        for match in re.findall(rb"w3d-source-fingerprint:([a-z-]+)=([0-9a-f]{64});", binary.read_bytes())
    }
    fingerprints = {digest.decode() for _, digest in markers}
    require({crate.decode() for crate, _ in markers} == ENGINE_CRATES and len(fingerprints) == 1,
            "app binaries are missing consistent engine source fingerprint markers")
    return {"bundleIdentifier": BUNDLE_ID,
            "binariesSHA256": {binary.name: sha256(binary) for binary in binaries},
            "engineSourceSHA256": fingerprints.pop(), "plistSHA256": sha256(plist),
            "appSHA256": hash_tree(app.rglob("*"), app)}


def timestamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def run(args):
    app, out = args.app.resolve(), args.out.resolve()
    identity = app_identity(app)
    source = args.source_root.resolve() / "examples" / "ios-demo" / "Sources"
    sources = {name: sha256(source / name) for name in WORKLOAD_SOURCES}
    stamp_hash = None
    if args.engine_stamp:
        stamp = args.engine_stamp.read_text(encoding="utf-8").splitlines()
        require(f"fingerprint={identity['engineSourceSHA256']}" in stamp,
                "--engine-stamp fingerprint differs from the app binaries")
        stamp_hash = sha256(args.engine_stamp)
    out.mkdir(parents=True, exist_ok=False)
    token = str(uuid.uuid4()).upper()
    started = timestamp()

    def command(*argv, env=None):
        result = subprocess.run(argv, check=False, capture_output=True, text=True, timeout=30, env=env)
        with (out / "simctl.log").open("a", encoding="utf-8") as log:
            log.write(f"{argv!r} exited {result.returncode}\n{result.stdout}{result.stderr}\n")
        if result.returncode:
            raise ValueError(f"{' '.join(argv[:4])} failed; see {out / 'simctl.log'}")
        return result.stdout.strip()

    def simctl(*argv, env=None):
        return command("xcrun", "simctl", *argv, env=env)

    inventory = json.loads(simctl("list", "devices", "booted", "-j"))
    device = next((
        {"udid": args.device, "name": entry["name"], "runtime": runtime}
        for runtime, entries in inventory["devices"].items() if ".SimRuntime.iOS-" in runtime
        for entry in entries if entry["udid"] == args.device and entry["state"] == "Booted"
        and entry["isAvailable"]
    ), None)
    require(device is not None, "the explicit UDID must be an available, already booted iOS simulator")
    inputs = dict(identity, app=str(app), sceneSourceSHA256=sources["DemoScene.swift"],
                  workloadSourcesSHA256=sources, runnerSHA256=sha256(Path(__file__)),
                  engineStampSHA256=stamp_hash)
    manifest = {"pairID": args.pair_id, "label": args.label, "runID": token, "startedAtUTC": started,
                "device": device, "xcode": command("xcodebuild", "-version"),
                "host": {"macOS": platform.mac_ver()[0], "architecture": platform.machine()},
                "inputs": inputs}
    write_json(out / "inputs.json", manifest)

    simctl("install", args.device, str(app))
    installed = Path(simctl("get_app_container", args.device, BUNDLE_ID, "app"))
    for filename, digest in identity["binariesSHA256"].items():
        require(sha256(installed / filename) == digest, f"installed {filename} hash differs")
    require(sha256(installed / "Info.plist") == identity["plistSHA256"], "installed Info.plist hash differs")
    data = Path(simctl("get_app_container", args.device, BUNDLE_ID, "data"))
    result_path = data / "tmp" / f"W3DFixedScene-{token}.json"
    require(not result_path.exists(), "unexpected result file before launch")
    time.sleep(2)
    env = {key: value for key, value in os.environ.items() if not key.startswith("SIMCTL_CHILD_")}
    env.update(SIMCTL_CHILD_W3D_FIXED_SCENE_RUN_ID=token, SIMCTL_CHILD_W3D_PREWARM="1",
               SIMCTL_CHILD_W3D_REQUIRE_GPU="1")

    try:
        simctl("launch", "--terminate-running-process", args.device, BUNDLE_ID, "--fixed-scene", env=env)
        deadline = time.monotonic() + 75
        while not result_path.is_file():
            require(time.monotonic() < deadline, "no benchmark evidence within 75 seconds")
            time.sleep(0.2)
        raw = result_path.read_bytes()
        (out / "app-record.json").write_bytes(raw)
        record = json.loads(raw)
        validate_record(record, token)
    except BaseException:
        try:
            simctl("terminate", args.device, BUNDLE_ID)
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            print(f"cleanup: {error}", file=sys.stderr)
        raise
    simctl("terminate", args.device, BUNDLE_ID)
    write_json(out / "result.json", dict(manifest, endedAtUTC=timestamp(), benchmark=record))
    print(out / "result.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app", type=Path, required=True, help="path to the built WGPU3DDemo.app")
    parser.add_argument("--device", type=lambda value: str(uuid.UUID(value)).upper(), required=True,
                        help="explicit UDID of the already booted iOS simulator")
    parser.add_argument("--out", type=Path, required=True, help="new directory for evidence")
    parser.add_argument("--pair-id", required=True, help="identifier shared by the runs in a pair")
    parser.add_argument("--label", required=True, help="run label (for example A1, A2, A or B)")
    parser.add_argument("--source-root", type=Path, default=Path(__file__).resolve().parents[2],
                        help="checkout for the app's Swift workload hashes (default: runner's checkout)")
    parser.add_argument("--engine-stamp", type=Path, help="optional WGPU3DEngineFFI.stamp from the input build")
    args = parser.parse_args()
    try:
        run(args)
    except (OSError, ValueError, TypeError, KeyError, plistlib.InvalidFileException,
            subprocess.SubprocessError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
