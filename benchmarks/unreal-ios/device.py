#!/usr/bin/env python3
"""Operate an authorized U03 iPhone checkpoint session with local build provenance."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import fcntl
import json
import math
from pathlib import Path, PurePosixPath
import plistlib
import re
import shutil
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import uuid

import footprint
import geometry_mask
import geometry_resolve
from evidence import image_compare, require
from scenes import PROFILE, digest, json_read, validate


RUST_BUNDLE = "com.wgpu3d.bench.unreal.rust"
UE_ROOT = "Documents/UnrealMobileBench"
SIZE = [1206, 2622]
ALIGNED_SIZE = [1208, 2624]
PIXEL_PROTOCOL = "ios4_1208x2624_v1"
IFC_RECEIPT_PROTOCOL = "exact_vertices_indices_background_v1"
SCENE = "U03"
DENSITIES = ("1x", "ifc_v1")
ALIGNED_VARIANTS = {"1x": "u03_ios4_v1", "ifc_v1": "ifc_ios4_v1"}
FPS = 60
FPS_CHOICES = (30, FPS)
UDID = re.compile(r"[0-9A-Fa-f]{8}-[0-9A-Fa-f]{16}")
UE_ID = re.compile(r"[0-9a-fA-F]{32}")
CKPT = re.compile(r"CP[0-9]{2}")
BASE = ["xcrun", "devicectl", "device"]


def bundle(target, fps=FPS):
    if target == "rust":
        return RUST_BUNDLE
    return f"org.wgpu3d.mobilebench.{target}.fps{fps}"


def utc(value):
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    require(parsed.utcoffset() == timedelta(0), "Expected an explicit UTC timestamp")
    return parsed


def now():
    return datetime.now(timezone.utc)


def write_json(path, obj):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(obj, stream, indent=2, sort_keys=True)
        stream.write("\n")


def file_hash(path):
    require(path.is_file() and not path.is_symlink(), f"Missing regular file {path}")
    return digest(path)


def local(*args):
    result = subprocess.run([str(arg) for arg in args], capture_output=True, timeout=90)
    if result.returncode:
        raise ValueError(result.stderr.decode(errors="replace").strip() or f"{args[0]} failed")
    return result.stdout


def render_size(manifest):
    render = manifest["render_config"]
    dimensions = [render["reference_width_px"], render["reference_height_px"]]
    protocol = manifest["unreal_ios"].get("pixel_protocol")
    require((protocol, dimensions) in ((None, SIZE), (PIXEL_PROTOCOL, ALIGNED_SIZE)),
            "The viewport size and pixel protocol do not agree")
    return dimensions


def pack_variant(entry, manifest):
    density = entry["density"]
    require(entry["scene"] == SCENE and density in DENSITIES, "Unsupported device workload")
    dimensions = render_size(manifest)
    return ALIGNED_VARIANTS[density] if dimensions == ALIGNED_SIZE else (density if density != "1x" else None)


def pack_data(packs, density="1x"):
    entry, manifest = validate(packs, (SCENE, density))
    require((entry["scene"], entry["density"]) == (SCENE, density), "Pack returned a different workload")
    require(json_read(packs / "index.json").get("variant") == pack_variant(entry, manifest),
            "Pack variant does not match the selected viewport protocol")
    return entry, manifest


def capture_binding(pack, fps=FPS):
    entry, manifest = pack
    return {"scene": entry["scene"], "density": entry["density"],
            **({"target_fps": fps} if fps != FPS else {}),
            "drawable_px": render_size(manifest),
            "pixel_protocol": manifest["unreal_ios"].get("pixel_protocol"),
            "manifest_sha256": entry["manifest_sha256"], "replay_sha256": entry["replay_sha256"]}


def matches_capture_binding(record, pack, fps=FPS):
    expected = capture_binding(pack, fps)
    if record.get("target_fps", FPS) != fps:
        return False
    # Existing native U03/1x captures predate the explicit dimension and variant fields.
    # Their validated manifest and replay hashes still bind them to this one workload.
    if pack_variant(*pack) is None:
        optional = {"scene", "density", "drawable_px", "pixel_protocol"}
        expected = {key: value for key, value in expected.items() if key in record or key not in optional}
    return all(record.get(key) == value for key, value in expected.items())


def matched_workload(record, profile, entry, fps=FPS):
    expected = {"bundle_id": bundle(profile, fps), "profile": profile, "scene": entry["scene"],
                "density": entry["density"], "fps": fps}
    require(all(record.get(k) == v for k, v in expected.items()), "UE workload or bundle does not match")


def verify_packaged_workload(pack, read, digest, ue_receipt):
    """Revalidate the workload inputs embedded in the local benchmark app."""
    entry, manifest = pack
    if ue_receipt is None:
        index = read("GeneratedAssets", "index.json")
        variant = pack_variant(entry, manifest)
        exact = [row for row in index["scenes"]
                 if (row["scene"], row["density"]) == (entry["scene"], entry["density"])]
        require(index.get("variant") == variant and exact == [entry]
                and (variant is None or index["scenes"] == [entry]),
                "Rust embedded pack index or variant differs from the local pack")
        packaged = f"{entry['scene']}_{entry['density']}"
        require(digest("GeneratedAssets", packaged, "manifest.json") == entry["manifest_sha256"],
                "Rust embedded manifest differs")
        for filename, sha in manifest["asset_hashes"]["payloads"].items():
            require(digest("GeneratedAssets", packaged, filename) == sha, f"Rust embedded payload differs: {filename}")
        return None

    receipt = ue_receipt
    inputs = receipt["packaged_bench_input_sha256"]
    expected = "cookeddata/unrealmobilebench/content/benchinput"
    require(f"{expected}/run.json" in inputs and f"{expected}/manifest.json" in inputs,
            "UE app receipt lacks run and manifest input hashes")
    for relative, sha in inputs.items():
        path = PurePosixPath(relative)
        require(path.parent == PurePosixPath(expected) and digest(*path.parts) == sha,
                f"UE packaged input differs: {relative}")
    ue_run = read(*PurePosixPath(expected).parts, "run.json")
    require(ue_run.get("status") == "prepared"
            and all(receipt.get(k) == v for k, v in ue_run.items() if k != "status"),
            "UE packaged run differs from receipt")
    require(digest(*PurePosixPath(expected).parts, "manifest.json") == entry["manifest_sha256"],
            "UE embedded manifest content differs from build receipt")
    return ue_run


def preflight(target, app, receipt_path, team, pack, *, fps=FPS, require_exact_ifc=False):
    entry, manifest = pack
    expected_bundle = bundle(target, fps)
    if require_exact_ifc:
        require(target != "rust" and entry["density"] == "ifc_v1" and render_size(manifest) == ALIGNED_SIZE,
                "Exact IFC UE receipts require an aligned IFC UE build")
    app = app.resolve(strict=True)
    require(app.suffix == ".app" and app.is_dir(), "Expected an archived .app directory")
    info = plistlib.loads((app / "Info.plist").read_bytes())
    require(info.get("CFBundleIdentifier") == expected_bundle
            and info.get("CFBundleSupportedPlatforms") == ["iPhoneOS"], "Unexpected app ID or platform")
    name = info["CFBundleExecutable"]
    require(re.fullmatch(r"[A-Za-z0-9_-]+", name), "Invalid executable name")
    exe = app / name
    exe_hash = file_hash(exe)
    require(local("xcrun", "lipo", "-archs", exe).strip() == b"arm64", "Expected physical iOS arm64")
    require(re.search(rb"^\s*platform\s+IOS\s*$", local("xcrun", "vtool", "-show-build", exe), re.M),
            "Expected an iOS Mach-O architecture")
    local("codesign", "--verify", "--deep", "--strict", app)
    entitlements = plistlib.loads(local("codesign", "--display", "--entitlements", "-",
                                       "--xml", app))
    require(entitlements.get("com.apple.developer.team-identifier") == team
            and entitlements.get("application-identifier") == f"{team}.{expected_bundle}"
            and entitlements.get("get-task-allow") is True, "Expected the approved development signature")
    provisioning = app / "embedded.mobileprovision"
    provision_hash = file_hash(provisioning)
    provision = plistlib.loads(local("security", "cms", "-D", "-i", provisioning))
    require(team in provision.get("TeamIdentifier", []) and provision.get("ProvisionedDevices"),
            "Expected a local development provisioning profile")
    provision_expires = provision["ExpirationDate"].replace(tzinfo=timezone.utc)
    require(provision_expires > now(), "Development provisioning profile has expired")

    if target == "rust":
        require(receipt_path is None, "Rust uses the adjacent XCArchive Info.plist")
        archive = app.parents[2]
        require(archive.suffix == ".xcarchive" and app.parent == archive / "Products/Applications",
                "Use the physical-device XCArchive app under Products/Applications")
        receipt_path = archive / "Info.plist"
        archive_info = plistlib.loads(receipt_path.read_bytes())["ApplicationProperties"]
        require(archive_info["CFBundleIdentifier"] == expected_bundle
                and archive_info.get("Team") == team, "Rust XCArchive receipt identity mismatch")
        ue_receipt = None
    else:
        require(receipt_path is not None and app.parent == receipt_path.resolve().parent / "archive/Payload",
                "Use the packaged UE archive/Payload app with its build.json")
        receipt = ue_receipt = json_read(receipt_path)
        matched_workload(receipt, target, entry, fps)
        require(receipt["status"] == "packaged" and receipt["target"] == "iOS arm64 Shipping"
                and receipt["signing_team"] == team and Path(receipt["app"]).resolve() == app
                and receipt["manifest_sha256"] == entry["manifest_sha256"]
                and receipt["source_payloads_sha256"] == manifest["asset_hashes"]["payloads"]
                and receipt["executable_sha256"] == exe_hash
                and receipt["checkpoint"] == "", "UE Shipping build receipt does not match this app or pack")
        ipa = Path(receipt["ipa"])
        require(ipa.parent.resolve() == app.parent.parent and file_hash(ipa) == receipt["ipa_sha256"],
                "UE IPA differs from the signed build receipt")
    ue_run = verify_packaged_workload(
        pack, lambda *parts: json_read(app.joinpath(*parts)),
        lambda *parts: file_hash(app.joinpath(*parts)), ue_receipt,
    )

    return {
        "target": target, "app": str(app), "bundle_id": expected_bundle, "team": team,
        "executable_sha256": exe_hash, "provision_sha256": provision_hash,
        "codesign_resources_sha256": file_hash(app / "_CodeSignature/CodeResources"),
        "build_receipt": str(receipt_path.resolve()), "build_receipt_sha256": file_hash(receipt_path),
        **capture_binding(pack, fps), "ue_packaged_run": ue_run,
        **({"ifc_receipt_protocol": IFC_RECEIPT_PROTOCOL} if require_exact_ifc else {}),
    }, provision["ProvisionedDevices"]


class Device:
    def __init__(self, udid, deadline, out, *, start_by=None):
        self.udid = udid
        self.deadline = deadline
        self.start_by = start_by
        self.out = out
        self.n = 0
        self.trace_budget = None

    def command(self, operation, args, cap):
        seconds = min(cap, math.floor((self.deadline - now()).total_seconds()))
        if self.trace_budget is not None:
            seconds = min(seconds, self.trace_budget.timeout(cap))
        require(seconds >= 2, "Device deadline reached")
        self.n += 1
        record = self.out / f"{self.n:03d}-{operation}.json"
        log = record.with_suffix(".log")
        cmd = BASE + args + ["--device", self.udid, "--timeout", str(seconds - 1),
                             "--json-output", str(record)]
        return cmd, record, log, seconds

    def call(self, operation, args, cap=20, *, missing_source=None):
        cmd, record, log, seconds = self.command(operation, args, cap)
        write_json(log.with_suffix(".command.json"), {"argv": cmd, "started_utc": now().isoformat()})
        with log.open("xb") as stream:
            if self.trace_budget is not None:
                require(seconds <= self.trace_budget.timeout(cap),
                        "Trace device command timeout exceeds the remaining slot budget")
            result = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, timeout=seconds)
        if self.trace_budget is not None:
            self.trace_budget.check()
        if result.returncode:
            if missing_source and is_missing(record, log, missing_source):
                return None
            raise ValueError(f"devicectl {operation} failed ({result.returncode}); see {log}")
        require(record.is_file(), f"Missing devicectl receipt {record}")
        receipt = json_read(record)
        require(receipt.get("info", {}).get("outcome") == "success",
                f"devicectl {operation} receipt did not report success: {record}")
        return receipt

    @contextmanager
    def launch(self, app_id, args, cap):
        cmd, _, log, _ = self.command("launch", ["process", "launch", "--terminate-existing", "--console"], cap)
        cmd.append(app_id)
        if tuple(args) == footprint.FLAGS["unreal"] or "-BenchGeometryMaskV2" in args:
            # Protect the UE flag from devicectl's short-option parser.
            cmd.append("--")
        cmd.extend(args)
        write_json(log.with_suffix(".command.json"), {"argv": cmd, "started_utc": now().isoformat()})
        with log.open("xb") as stream:
            require(now() < min(self.deadline, self.start_by or self.deadline),
                    "Device launch start deadline reached")
            process = subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT)
            try:
                yield process, log
            finally:
                if process.poll() is None:
                    # devicectl forwards this signal to the exact app launched with --console.
                    process.terminate()
                    try:
                        process.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=2)
                        raise ValueError(f"Could not confirm benchmark app shutdown; see {log}")

    def copy(self, app_id, source, destination, *, missing_ok=False, cap=20):
        return self.call("copy", ["copy", "from", "--domain-type", "appDataContainer",
                                  "--domain-identifier", app_id, "--source", source,
                                  "--destination", str(destination)], cap,
                         missing_source=source if missing_ok else None)

    def sessions(self, app_id, cap=20):
        domain = ["info", "files", "--domain-type", "appDataContainer", "--domain-identifier", app_id,
                  "--no-recurse"]
        # The first launch may not have created the benchmark folder. CoreDevice
        # reports a generic listing error for that child; check its name only.
        parent = PurePosixPath(UE_ROOT).parent.as_posix()
        folder = PurePosixPath(UE_ROOT).name
        scoped = self.call("find-benchmark-folder", [*domain, "--subdirectory", parent,
                                                       "--search", folder], cap)
        if folder not in file_basenames(scoped):
            return set()
        receipt = self.call("list-sessions", [*domain, "--subdirectory", UE_ROOT], cap)
        return session_ids(receipt)


def is_missing(record, log, source):
    text = log.read_text(errors="replace")
    if record.is_file():
        try:
            value = json_read(record)
        except ValueError:
            value = {}
        error = value.get("error") or {}
        if (error.get("domain"), error.get("code")) == ("com.apple.dt.CoreDeviceError", 7000):
            description = error.get("userInfo", {}).get("NSLocalizedDescription", {}).get("string")
            return description == f"Failed to retrieve the file node for {source}"
        text += "\n" + record.read_text(errors="replace")
    posix = "NSPOSIXErrorDomain" in text and re.search(r"(?:error |[\"']code[\"']\s*:\s*)2\b", text)
    cocoa = "NSCocoaErrorDomain" in text and re.search(r"(?:error |[\"']code[\"']\s*:\s*)260\b", text)
    return bool(posix or cocoa or "No such file or directory" in text)


def file_basenames(receipt):
    rows = receipt.get("result", {}).get("files")
    require(isinstance(rows, list), "Unexpected devicectl file result; inspect the saved receipt")
    basenames = set()
    for row in rows:
        require(isinstance(row, dict), "Unexpected devicectl file entry")
        names = [row.get(field) for field in ("name", "path", "relativePath")]
        require(any(isinstance(value, str) for value in names), "File result has no recognized path")
        basenames.update(PurePosixPath(value).name for value in names if isinstance(value, str))
    return basenames


def session_ids(receipt):
    return {name for name in file_basenames(receipt) if UE_ID.fullmatch(name)}


def rust_args(profile, run_id, mode, entry, fps=FPS):
    return ["--scene", entry["scene"], "--density", entry["density"], "--profile", profile,
            "--target-fps", str(fps), "--mode", mode, "--run-id", run_id]


def png_hash(path, size=None):
    if size is None:
        size = SIZE
    sha = file_hash(path)
    require(32 < path.stat().st_size < 32 * 1024**2, f"{path}: empty or excessive PNG")
    with path.open("rb") as stream:
        header = stream.read(29)
        stream.seek(-12, 2)
        end = stream.read()
    require(header[:16] == image_compare.PNG_SIG + b"\0\0\0\rIHDR"
            and list(struct.unpack(">II", header[16:24])) == size
            and header[24] == 8 and header[25] in (2, 6)
            and end == b"\0\0\0\0IEND\xaeB\x60\x82", f"{path}: invalid native RGB/RGBA PNG")
    return sha


def camera_light_bounds(manifest, pose, size):
    # Solve the six camera-space plane distances from the packaged pose and
    # ranges, independently of the app's recorded render statistics.
    def dot(a, b):
        return sum(x * y for x, y in zip(a, b))

    def subtract(a, b):
        return [x - y for x, y in zip(a, b)]

    def cross(a, b):
        return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]

    def unit(vector):
        magnitude = math.sqrt(dot(vector, vector))
        require(magnitude > 0, "Camera light bounds require a nondegenerate pose")
        return [value / magnitude for value in vector]

    camera = manifest["camera_path"]
    forward = unit(subtract(pose["target"], pose["eye"]))
    right = unit(cross(forward, pose["up"]))
    up = cross(right, forward)
    vertical = math.tan(math.radians(camera["fov_y_deg"]) / 2)
    horizontal = vertical * size[0] / size[1]
    minimum = maximum = 0
    for light in manifest["lighting"]["local_lights"]:
        delta = subtract(light["position"], pose["eye"])
        depth = dot(delta, forward)
        margin = light["range"] + min(
            depth - camera["near"], camera["far"] - depth,
            (depth * horizontal - abs(dot(delta, right))) / math.hypot(1, horizontal),
            (depth * vertical - abs(dot(delta, up))) / math.hypot(1, vertical),
        )
        unbounded = light["range"] <= 0
        minimum += unbounded or margin >= 0.0001
        maximum += unbounded or margin >= -0.0001
    return minimum, maximum


def rust_observation(observed, profile, manifest, pose, label, fps=FPS):
    size = render_size(manifest)
    require(observed.get("drawable_px") == size
            and observed.get("msaa_samples_engine_reported") == PROFILE[profile]
            and observed.get("requested_fps") == fps
            and observed.get("configured_features") == sorted(manifest["unreal_ios"]["required_features"]),
            f"Rust {label} observed viewport, AA, FPS or features differ from the workload")
    if fps != FPS:
        pacer = observed.get("display_link_pacer") or {}
        requested = [pacer.get(key) for key in ("minimum_fps", "maximum_fps", "preferred_fps")]
        intervals = pacer.get("target_intervals_s")
        require(requested == [fps, fps, fps] and isinstance(intervals, list) and len(intervals) == 8
                and all(type(value) in (float, int) and value > 0 and abs(1 / value - fps) <= 0.5
                        for value in intervals),
                f"Rust {label} display-link pacer did not establish {fps} Hz")
    registered = observed.get("registered_local_lights")
    selected = observed.get("selected_local_lights")
    cap = observed.get("local_light_selection_cap")
    lower, upper = camera_light_bounds(manifest, pose, size)
    require(type(registered) is int and registered == manifest["unreal_ios"]["local_light_count"]
            and type(selected) is int and lower <= selected <= upper <= registered
            and type(cap) is int and cap == 16 and upper <= cap
            and observed.get("local_lights_engine_reported") == selected
            and observed.get("reachable_local_lights_min") == lower
            and observed.get("reachable_local_lights_max") == upper,
            f"Rust {label} lighting mismatch: registered={registered}, selected={selected}, "
            f"expected selected={lower}…{upper}, cap={cap}")

    if size == ALIGNED_SIZE:
        require(observed.get("pixel_protocol") == PIXEL_PROTOCOL
                and observed.get("physical_or_simulated_panel_px") == SIZE
                and observed.get("drawable_minus_panel_px") == [2, 2]
                and observed.get("viewport_presentation_policy") == "centered_unscaled_drawable_full_readback",
                f"Rust {label} did not confirm aligned drawable and physical panel geometry")
    else:
        require(observed.get("pixel_protocol") is None, f"Rust {label} reported an unexpected pixel protocol")
    if manifest.get("density_label") == "ifc_v1":
        triangles = sum(mesh["triangle_count"] for mesh in manifest["meshes"])
        require(observed.get("registered_meshes") == len(manifest["meshes"])
                and observed.get("registered_nodes") == len(manifest["nodes"])
                and observed.get("registered_mesh_triangles") == triangles
                and 0 < observed.get("frame_nodes_drawn", 0) <= len(manifest["nodes"])
                and 0 < observed.get("frame_triangles", 0) <= triangles,
                f"Rust {label} did not confirm all IFC geometry was registered and the frame rendered it")


def rust_report(report, profile, run_id, pack, mode, fps=FPS):
    entry, manifest = pack
    require(report.get("status") == "device_capture_pending_trace", f"Rust reported {report.get('status')}: {report.get('error')}")
    require((report["schema"], report["engine"], report["renderer"], report["platform"])
            == ("w3d-unreal-ios/rust-run/1", "rust", "wgpu_metal", "ios_device")
            and (report["scene"], report["density"], report["profile"], report["target_fps"], report["mode"], report["run_id"])
            == (entry["scene"], entry["density"], profile, fps, mode, run_id),
            "Rust launched a different workload, profile or mode")
    require((report["manifest_sha256"], report["replay_sha256"])
            == (entry["manifest_sha256"], entry["replay_sha256"]), "Rust reported a different pack")
    checkpoints = manifest["checkpoints"]
    rust_observation(report.get("initial_render_profile") or {}, profile, manifest,
                     manifest["camera_path"]["keyframes"][0], "initial pose", fps)
    if mode == "checkpoints":
        require(report["checkpoint_kind"] == "resolved_drawable_srgb8"
                and [row["id"] for row in report["checkpoints"]] == checkpoint_ids(manifest),
                "Rust returned an incomplete or reordered checkpoint set")
        for row, pose in zip(report["checkpoints"], checkpoints, strict=True):
            rust_observation(row.get("observed_render_profile") or {}, profile, manifest, pose, row["id"], fps)
    else:
        require(report.get("post_measurement_light_probe_checkpoint") == checkpoints[-1]["id"],
                "Rust replay did not identify the fixed post-measurement lighting pose")
        duration = manifest["render_config"]["duration_s"]
        elapsed = report.get("observed_measure_s")
        require(report.get("requested_measure_s") == duration and type(elapsed) in (float, int)
                and duration <= elapsed <= duration + 0.050,
                "Rust measured replay exceeded its fixed boundary allowance")
        if fps != FPS or "last_included_route_elapsed_s" in report:
            phase = report.get("last_included_route_elapsed_s")
            first = report.get("first_included_display_link_index")
            last = report.get("last_included_display_link_index")
            excluded = report.get("excluded_end_display_link_index")
            callbacks = report.get("display_link_callbacks")
            require(type(phase) in (float, int) and 0 <= phase < duration
                    and all(type(value) is int for value in (first, last, excluded, callbacks))
                    and 0 < first <= last < excluded and callbacks == last - first + 1
                    and report.get("max_end_overshoot_s") == 0.050
                    and math.isclose(report.get("end_overshoot_s", -1), elapsed - duration, abs_tol=1e-8),
                    "Rust reported inconsistent callback-window evidence")
    rust_observation(report.get("observed_render_profile") or {}, profile, manifest,
                     checkpoints[-1], "final pose", fps)


def ue_report(report, profile, checkpoint, remote, installed, pack, fps=FPS):
    require(report.get("schema") == "unreal-ios-app-telemetry/1" and report.get("session") == remote,
            "UE result session identity is invalid")
    require(report.get("checkpoint") == checkpoint,
            f"UE launch checkpoint ignored: expected {checkpoint!r}, got {report.get('checkpoint')!r}")
    expected = "checkpoint_finished" if checkpoint else "measurement_finished"
    require(report.get("status") == expected, f"UE reported {report.get('status')}")
    require(report["run"] == installed["ue_packaged_run"], "UE reported a different packaged run")
    entry, manifest = pack
    matched_workload(report["run"], profile, entry, fps)
    deferred = int(profile == "deferred")
    width, height = render_size(manifest)
    required = {
        "viewport_width_px": width, "viewport_height_px": height,
        "scene_view_unscaled_width_px": width, "scene_view_unscaled_height_px": height,
        "observed_frame_pace": fps, "mobile_shading_path_cvar": deferred,
        "engine_mobile_shading_path": deferred, "mobile_aa_cvar": 0 if deferred else 3,
        "engine_default_msaa_samples": PROFILE[profile], "msaa_configured_samples": PROFILE[profile],
        "msaa_cvar": PROFILE[profile], "primary_screen_percentage_cvar": 100,
        "secondary_screen_percentage_cvar": 100, "dynamic_resolution_cvar": 0,
        "placed_local_lights": manifest["unreal_ios"]["local_light_count"],
        "mobile_hdr_intermediate_cvar": 1,
    }
    if fps != FPS:
        panel_rate = report.get("ios_max_screen_refresh_hz")
        require(type(panel_rate) is int and panel_rate >= fps and panel_rate % fps == 0
                and report.get("requested_frame_pace_supported") is True
                and report.get("requested_frame_pace_set") is True, "UE 30 Hz pacer was not supported and set")
        required.update(requested_frame_pace=fps, vsync_cvar=1, rhi_sync_interval_cvar=panel_rate // fps)
    if required["placed_local_lights"]:
        required["mobile_forward_local_lights_mode_cvar"] = 1
    if [width, height] == ALIGNED_SIZE:
        required.update(ios_native_screen_width_px=SIZE[0], ios_native_screen_height_px=SIZE[1],
                        mobile_content_scale_factor_cvar=0, ios_cached_content_scale_request=0)
        if checkpoint:
            required.update(checkpoint_capture_requested=True, checkpoint_capture_callback_received=True,
                            checkpoint_capture_width_px=width, checkpoint_capture_height_px=height)
    if entry["density"] == "ifc_v1":
        identity = installed.get("ifc_receipt_protocol")
        require(identity in (None, IFC_RECEIPT_PROTOCOL), "Unknown IFC UE receipt protocol")
        exact = identity == IFC_RECEIPT_PROTOCOL or "ifc_loaded_indices" in report
        expected_meshes = {mesh["id"]: mesh for mesh in manifest["meshes"]}
        loaded_meshes = report.get("ifc_loaded_meshes") or {}
        require(loaded_meshes.keys() == expected_meshes.keys(), "UE IFC cooked mesh inventory differs")
        for name, mesh in expected_meshes.items():
            loaded = loaded_meshes[name]
            require(loaded.get("triangles") == mesh["triangle_count"],
                    f"UE IFC cooked triangle count differs for {name}")
            if exact:
                require(loaded.get("render_vertices") == mesh["vertex_count"]
                        and loaded.get("indices") == mesh["index_count"],
                        f"UE IFC exact cooked vertex or index count differs for {name}")
            else:
                require(0 < loaded.get("render_vertices", 0) <= mesh["index_count"],
                        f"UE IFC cooked vertex count differs for {name}")
        required.update(scene_component_nodes=len(manifest["nodes"]), source_instances=0,
                        ifc_loaded_triangles=sum(mesh["triangle_count"] for mesh in expected_meshes.values()))
        if exact:
            required.update(ifc_loaded_render_vertices=sum(mesh["vertex_count"] for mesh in expected_meshes.values()),
                            ifc_loaded_indices=sum(mesh["index_count"] for mesh in expected_meshes.values()),
                            aligned_background_draw_submitted=True)
            require(report.get("aligned_background_draw_submitted") is True,
                    "UE IFC aligned background draw was not submitted")
        else:
            required["ifc_loaded_render_vertices"] = sum(mesh["render_vertices"] for mesh in loaded_meshes.values())
    for key, expected in required.items():
        require(report.get(key) == expected, f"UE {key}: expected {expected}, got {report.get(key)!r}")
    expect_view_aa = (0,) if deferred else (0, 3)
    require(report.get("scene_view_aa") in expect_view_aa
            and report.get("local_light_grid_capacity_cvar", -1) >= required["placed_local_lights"]
            and "Metal" in report.get("rhi", ""), "UE scene-view AA, local light grid or RHI does not match")


def checkpoint_ids(manifest):
    ids = [row["id"] for row in manifest["checkpoints"]]
    require(ids and len(ids) == len(set(ids)) and all(CKPT.fullmatch(cp) for cp in ids),
            "Pack checkpoint IDs are invalid")
    return ids


def requires_exact_ifc(out, target, pack):
    return (target != "rust" and pack_variant(*pack) == ALIGNED_VARIANTS["ifc_v1"]
            and (out / "rust-reuse.json").is_file())


def install(dev, args, pack):
    require(not requires_exact_ifc(args.out, args.target, pack) or args.require_exact_ifc,
            "A reused aligned IFC baseline requires --require-exact-ifc for each UE profile")
    evidence, provisioned = preflight(args.target, args.app, args.build, args.team, pack,
                                     fps=args.fps, require_exact_ifc=args.require_exact_ifc)
    require(dev.udid.upper() in {value.upper() for value in provisioned},
            "The selected UDID is not authorized by this app's provisioning profile")
    directory = args.out / "installs" / args.target
    directory.mkdir(parents=True, exist_ok=False)
    dev.out = directory
    write_json(directory / "preflight.json", evidence)
    dev.call("install", ["install", "app", evidence["app"]], cap=180)
    write_json(directory / "installed.json", evidence)
    print(directory / "installed.json")


def installed_build(out, target, pack, fps=FPS):
    installed = json_read(out / "installs" / target / "installed.json")
    require(installed.get("target") == target and installed.get("bundle_id") == bundle(target, fps)
            and matches_capture_binding(installed, pack, fps), "Install receipt does not match the selected pack")
    require(not requires_exact_ifc(out, target, pack)
            or installed.get("ifc_receipt_protocol") == IFC_RECEIPT_PROTOCOL,
            "A reused aligned IFC baseline requires exact UE install receipts for capture and image comparisons")
    path = Path(installed["build_receipt"])
    require(file_hash(path) == installed["build_receipt_sha256"], "Build receipt changed since installation")
    app = Path(installed["app"])
    require(file_hash(app / "_CodeSignature/CodeResources") == installed["codesign_resources_sha256"],
            "App signature resources changed since installation")
    info = plistlib.loads((app / "Info.plist").read_bytes())
    require(file_hash(app / info["CFBundleExecutable"]) == installed["executable_sha256"],
            "Executable changed since installation")
    return installed


def wait_rust_report(dev, app_id, run_id, remote_file, destination, process, log, cap):
    marker = re.compile(rf"^W3D-RUST-RUN {re.escape(run_id)} [a-z_]+$", re.MULTILINE)
    end = min(dev.deadline - timedelta(seconds=5), now() + timedelta(seconds=cap))
    while now() < end:
        console = log.read_text(errors="replace")
        if marker.search(console):
            dev.copy(app_id, remote_file, destination)
            return json_read(destination)
        require(process.poll() is None, f"Rust stopped before writing its run report; see {log}")
        remaining = (end - now()).total_seconds()
        if remaining > 0:
            time.sleep(min(0.25, remaining))
    raise ValueError(f"Rust did not report completion for {run_id}; see {log}")


def wait_report(dev, app_id, remote_file, destination, process, log, cap):
    end = min(dev.deadline - timedelta(seconds=5), now() + timedelta(seconds=cap))
    while (remaining := math.floor((end - now()).total_seconds())) >= 2:
        require(process.poll() is None, f"Benchmark app stopped before reporting; see {log}")
        if dev.copy(app_id, remote_file, destination, missing_ok=True, cap=min(20, remaining)) is not None:
            return json_read(destination)
        pause = min(1.0, (end - now()).total_seconds())
        if pause > 0:
            time.sleep(pause)
    raise ValueError(f"No report at {remote_file} within the capture budget; see {log}")


def wait_new_session(dev, app_id, before, process, log):
    end = min(dev.deadline - timedelta(seconds=7), now() + timedelta(seconds=25))
    while (remaining := math.floor((end - now()).total_seconds())) >= 2:
        require(process.poll() is None, f"UE stopped before creating a session; see {log}")
        fresh = dev.sessions(app_id, cap=min(20, remaining)) - before
        require(len(fresh) <= 1, f"Multiple new UE sessions, cannot associate capture: {sorted(fresh)}")
        if fresh:
            return next(iter(fresh))
        pause = min(1.0, (end - now()).total_seconds())
        if pause > 0:
            time.sleep(pause)
    raise ValueError(f"UE did not create a fresh {UE_ROOT} session; see {log}")


def pull_rust_checkpoint(dev, app_id, remote_dir, report, checkpoint, destination, pack):
    entry, manifest = pack
    size = render_size(manifest)
    record = next(row for row in report["checkpoints"] if row["id"] == checkpoint)
    expected = f"{entry['scene']}_{entry['density']}_{checkpoint}.png"
    require(record["file"] == expected and [record["width"], record["height"]] == size,
            "Rust checkpoint record does not identify the required native image")
    dev.copy(app_id, f"{remote_dir}/{expected}", destination)
    require(png_hash(destination, size) == record["sha256"], "Rust reported checkpoint hash differs")


def footprint_proof(out, target, profile):
    paths = {"installed_sha256": out / "installs" / target / "installed.json",
             "gate_sha256": out / "gates" / profile / "all.json",
             "device_session_sha256": out / "device-session.json"}
    return {label: file_hash(path) for label, path in paths.items()}


def capture(dev, args, pack, *, replay=False):
    profile = args.profile
    fps = args.fps
    engine = args.engine
    target = "rust" if engine == "rust" else profile
    installed = installed_build(args.out, target, pack, fps)
    size = render_size(pack[1])
    app_id = installed["bundle_id"]
    root = args.out / ("replays" if replay else "captures") / profile
    checkpoint = "" if replay else args.checkpoint
    opted_in = replay and getattr(args, "footprint", False)
    footprint_receipt = {}
    if replay:
        require_replay_gate(args.out, profile, pack, fps)
        require(args.run in (1, 2, 3), "Run number must be 1–3")
        directory = root / engine / str(args.run)
        if opted_in:
            footprint.duration_seconds(pack[1]["render_config"]["duration_s"])
            footprint_receipt = {"footprint_protocol": footprint.SCHEMA, "run": args.run, "bundle_id": app_id,
                                 **footprint_proof(args.out, target, profile)}
    else:
        require(checkpoint in checkpoint_ids(pack[1]), "Checkpoint is not in this pack")
        directory = root / engine / checkpoint
    directory.mkdir(parents=True, exist_ok=False)
    dev.out = directory
    started = now().isoformat()
    mode = "replay" if replay else "checkpoints"
    artifacts = {}
    remote = None
    report_path = directory / ("report.json" if engine == "rust" else "session.json")
    failure = None
    try:
        if engine == "rust":
            if replay or checkpoint == "CP01":
                remote = str(uuid.uuid4())
                remote_dir = f"Documents/unreal-ios/{remote}"
                cap = 110 if replay else 90
                cmd_args = rust_args(profile, remote, mode, pack[0], fps)
                if opted_in:
                    cmd_args.extend(footprint.FLAGS[engine])
                with dev.launch(app_id, cmd_args, cap) as (process, log):
                    report = wait_rust_report(dev, app_id, remote, f"{remote_dir}/report.json",
                                              report_path, process, log, cap - 8)
                rust_report(report, profile, remote, pack, mode, fps)
            else:
                first = root / "rust" / "CP01"
                first_capture = json_read(first / "capture.json")
                remote = first_capture["session"]
                require(str(uuid.UUID(remote)) == remote, "Invalid earlier Rust run ID")
                report_path = first / "report.json"
                require(file_hash(report_path) == first_capture["report_sha256"]
                        and installed["executable_sha256"] == first_capture["executable_sha256"]
                        and matches_capture_binding(first_capture, pack, fps),
                        "Earlier Rust report or build changed")
                report = json_read(report_path)
                rust_report(report, profile, remote, pack, mode, fps)
                remote_dir = f"Documents/unreal-ios/{remote}"
            if not replay:
                image_path = directory / "viewport.png"
                pull_rust_checkpoint(dev, app_id, remote_dir, report, checkpoint, image_path, pack)
                artifacts["png_sha256"] = png_hash(image_path, size)
        else:
            before = dev.sessions(app_id)
            cmd_args = [f"-BenchCheckpoint={checkpoint}"] if checkpoint else []
            if opted_in:
                cmd_args.extend(footprint.FLAGS[engine])
            cap = 110 if replay else 55
            with dev.launch(app_id, cmd_args, cap) as (process, log):
                remote = wait_new_session(dev, app_id, before, process, log)
                remote_dir = f"{UE_ROOT}/{remote}"
                report = wait_report(dev, app_id, f"{remote_dir}/session.json", report_path, process, log, cap - 28)
            ue_report(report, profile, checkpoint, remote, installed, pack, fps)
            if not replay:
                image_path = directory / "viewport.png"
                dev.copy(app_id, f"{remote_dir}/viewport.png", image_path)
                artifacts["png_sha256"] = png_hash(image_path, size)
            else:
                csv = directory / "game-ticks.csv"
                dev.copy(app_id, f"{remote_dir}/game-ticks.csv", csv)
                artifacts["game_ticks_sha256"] = file_hash(csv)

        finished = now()
        require(finished < dev.deadline, "Device deadline elapsed during collection")
        if opted_in:
            summary = footprint.summarize(report, engine, pack[1]["render_config"]["duration_s"])
            footprint_receipt["footprint"] = summary
            require(summary["status"] == "AVAILABLE", summary.get("reason"))
    except (AttributeError, KeyError, OSError, StopIteration, TypeError, ValueError, struct.error,
            subprocess.SubprocessError) as error:
        if not opted_in:
            raise
        failure = error
        finished = now()
        footprint_receipt.setdefault("footprint", {"status": "UNAVAILABLE", "reason": str(error)})

    report_hash = (None if opted_in and (not report_path.is_file() or report_path.is_symlink())
                   else file_hash(report_path))
    write_json(directory / "capture.json", {
        "engine": engine, "profile": profile, "mode": mode, "checkpoint": checkpoint,
        "session": remote, **capture_binding(pack, fps), "executable_sha256": installed["executable_sha256"],
        "build_receipt_sha256": installed["build_receipt_sha256"],
        "codesign_resources_sha256": installed["codesign_resources_sha256"],
        "started_utc": started, "finished_utc": finished.isoformat(), "report": str(report_path.resolve()),
        "report_sha256": report_hash, **artifacts, **footprint_receipt,
        "comparative_timing": "unavailable_without_matched_instruments_traces",
    })
    if failure is not None:
        raise failure
    print(directory / "capture.json")


def validate_capture_files(directory, engine, profile, checkpoint, pack, installed, fps=FPS):
    checkpoint_dir = directory / checkpoint
    receipt = checkpoint_dir / "capture.json"
    record = json_read(receipt)
    png = checkpoint_dir / "viewport.png"
    sha = png_hash(png, render_size(pack[1]))
    require(record["engine"] == engine and record["profile"] == profile
            and record["checkpoint"] == checkpoint and record["mode"] == "checkpoints"
            and matches_capture_binding(record, pack, fps)
            and record["executable_sha256"] == installed["executable_sha256"]
            and record["png_sha256"] == sha,
            f"{engine} checkpoint provenance check failed")
    for key in ("build_receipt_sha256", "codesign_resources_sha256"):
        if key in record:
            require(record[key] == installed[key], f"{engine} capture {key} does not match the install")

    remote = record["session"]
    report_file = directory / "CP01/report.json" if engine == "rust" else checkpoint_dir / "session.json"
    require(file_hash(report_file) == record["report_sha256"], f"{engine} report hash differs")
    report = json_read(report_file)
    if engine == "rust":
        require(str(uuid.UUID(remote)) == remote, "Invalid Rust capture run ID")
        rust_report(report, profile, remote, pack, "checkpoints", fps)
        row = next(value for value in report["checkpoints"] if value["id"] == checkpoint)
        entry = pack[0]
        require(row["sha256"] == sha and [row["width"], row["height"]] == render_size(pack[1])
                and row["file"] == f"{entry['scene']}_{entry['density']}_{checkpoint}.png",
                "Rust checkpoint image does not match its raw report")
    else:
        require(UE_ID.fullmatch(remote), "Invalid UE capture session ID")
        ue_report(report, profile, checkpoint, remote, installed, pack, fps)
    return png, sha, receipt, report_file


def adopt_rust(args, pack):
    fps = args.fps
    source = args.source_out.resolve(strict=True)
    destination = args.out.resolve()
    require(not destination.exists() and not destination.is_relative_to(source),
            "Use a new sibling directory when reusing Rust captures")
    start, end = capture_window(source, pack, fps)

    installed = installed_build(source, "rust", pack, fps)
    files = {source / "device-session.json", source / "installs/rust/installed.json"}
    preflight = source / "installs/rust/preflight.json"
    if preflight.is_file():
        require(json_read(preflight) == installed, "Original Rust preflight receipt differs from installed receipt")
        files.add(preflight)
    for profile in PROFILE:
        seen = set()
        directory = source / "captures" / profile / "rust"
        sessions = set()
        for checkpoint in checkpoint_ids(pack[1]):
            png, sha, receipt, report_file = validate_capture_files(directory, "rust", profile, checkpoint, pack, installed, fps)
            require(sha not in seen, f"Rust {profile} repeats a checkpoint image")
            seen.add(sha)
            capture = json_read(receipt)
            require_capture_window(capture, start, end)
            sessions.add(capture["session"])
            files.update((png, receipt, report_file))
        require(len(sessions) == 1, f"Rust {profile} checkpoints come from more than one device run")

    require(destination.parent.is_dir(), "Create the parent directory for the new session first")
    with TemporaryDirectory(prefix=".adopt-rust-", dir=destination.parent) as scratch:
        staged = Path(scratch) / "verified"
        inventory = {}
        for path in sorted(files):
            relative = path.relative_to(source)
            target = staged / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            sha = file_hash(path)
            shutil.copyfile(path, target)
            require(file_hash(target) == sha, f"Copied Rust evidence differs: {relative}")
            inventory[relative.as_posix()] = sha
        write_json(staged / "rust-reuse.json", {
            "source_session": str(source), "source_session_sha256": inventory["device-session.json"],
            "rust_executable_sha256": installed["executable_sha256"],
            "rust_build_receipt_sha256": installed["build_receipt_sha256"],
            "source_files_sha256": inventory, **capture_binding(pack, fps),
        })
        require(not destination.exists(), "Destination was created during Rust evidence validation")
        staged.rename(destination)
    print(destination / "rust-reuse.json")
    return 0


def capture_window(out, pack, fps):
    session = json_read(out / "device-session.json")
    require(session.get("manifest_sha256") == pack[0]["manifest_sha256"]
            and session.get("target_fps", FPS) == fps
            and (fps == FPS and pack_variant(*pack) is None or matches_capture_binding(session, pack, fps)),
            "Source session belongs to a different pack or target pace")
    start = utc(session["started_utc"])
    end = utc(session["deadline_utc"])
    require(UDID.fullmatch(session.get("device_udid", "")) and start < end <= start + timedelta(minutes=45),
            "Source physical-device identity or time window is invalid")
    return start, end


def require_capture_window(record, start, end, label="Checkpoint"):
    require(start <= utc(record["started_utc"]) <= utc(record["finished_utc"]) < end,
            f"{label} receipt falls outside the authorized device window")


def gate_builds(out, profile, pack, fps):
    builds = {engine: installed_build(out, target, pack, fps)
              for engine, target in (("rust", "rust"), ("unreal", profile))}
    reuse_path = out / "rust-reuse.json"
    reuse = json_read(reuse_path) if reuse_path.is_file() else None
    if reuse is not None:
        require(matches_capture_binding(reuse, pack, fps)
                and reuse["rust_executable_sha256"] == builds["rust"]["executable_sha256"]
                and reuse["rust_build_receipt_sha256"] == builds["rust"]["build_receipt_sha256"],
                "Reused Rust baseline belongs to a different pack, build or target pace")
    return builds, reuse


def checkpoint_pair(out, profile, checkpoint, pack, fps, builds, reuse, window, seen, ue_sessions):
    paths = {}
    evidence = {}
    for engine in builds:
        directory = out / "captures" / profile / engine
        png, sha, receipt, report_file = validate_capture_files(
            directory, engine, profile, checkpoint, pack, builds[engine], fps)
        record = json_read(receipt)
        require_capture_window(record, *window)
        require(sha not in seen[engine], f"{engine} repeated a checkpoint image")
        if engine == "unreal":
            remote = record["session"]
            require(remote not in ue_sessions, "UE session was reused for different checkpoints")
            ue_sessions.add(remote)
        proof_files = (png, receipt, report_file, out / "installs" / builds[engine]["target"] / "installed.json",
                       out / "device-session.json")
        digest_by_path = {path.relative_to(out).as_posix(): file_hash(path) for path in proof_files}
        if engine == "rust" and reuse is not None:
            inventory = reuse["source_files_sha256"]
            require(all(inventory.get(path) == digest for path, digest in digest_by_path.items()),
                    "Reused Rust evidence changed")
        seen[engine].add(sha)
        paths[engine] = png
        evidence[engine] = digest_by_path
    return paths, evidence


def score_checkpoint(paths, pack):
    row = image_compare.compare_images(paths["unreal"], paths["rust"])
    if min(row["ref_foreground_ratio"], row["cand_foreground_ratio"]) < pack[1]["unreal_ios"]["minimum_checkpoint_foreground"]:
        row.update(status="FAIL", reason="Checkpoint foreground coverage is outside the fixture bounds")
    return row


def require_replay_gate(out, profile, pack, fps):
    start_end = capture_window(out, pack, fps)
    builds, reuse = gate_builds(out, profile, pack, fps)
    expected_builds = {engine: build["executable_sha256"] for engine, build in builds.items()}
    path = out / "gates" / profile / "all.json"
    gate = json_read(path)
    ids = checkpoint_ids(pack[1])
    require(gate.get("status") == "PASS" and gate.get("profile") == profile
            and matches_capture_binding(gate, pack, fps)
            and set(gate["checkpoints"]) == set(ids) and gate.get("executables") == expected_builds,
            "Replay requires a complete passing image comparison for both exact builds and pack")
    seal_path = path.with_suffix(".sha256.json")
    sealed = seal_path.is_file()
    if sealed:
        require(json_read(seal_path) == {"gate_sha256": file_hash(path)},
                "The complete image comparison changed since verification")
        require(set(gate["evidence_sha256"]) == set(ids), "Image gate has incomplete artifact hashes")
    else:
        require(fps == FPS and "evidence_sha256" not in gate, "The complete image comparison lacks its verification hash")

    seen = {"rust": set(), "unreal": set()}
    ue_sessions = set()
    for checkpoint in ids:
        row = gate["checkpoints"][checkpoint]
        require(row["status"] == "PASS", f"Image gate did not pass {checkpoint}")
        paths, evidence = checkpoint_pair(out, profile, checkpoint, pack, fps, builds, reuse,
                                          start_end, seen, ue_sessions)
        if sealed:
            require(gate["evidence_sha256"][checkpoint] == evidence,
                    f"Image gate evidence changed for {checkpoint}")
        else:
            # Historical 60 Hz gates did not store hashes for each receipt.
            # Recompute the result from their already validated raw captures.
            score = score_checkpoint(paths, pack)
            require(score == row and score["status"] == "PASS", f"Historical image gate changed for {checkpoint}")


def footprint_replay(out, profile, engine, run, pack, fps, window):
    target = "rust" if engine == "rust" else profile
    installed = installed_build(out, target, pack, fps)
    directory = out / "replays" / profile / engine / str(run)
    receipt = directory / "capture.json"
    evidence = {"capture_sha256": file_hash(receipt)}
    record = json_read(receipt)
    require(record.get("footprint_protocol") == footprint.SCHEMA,
            "Replay did not request the current footprint protocol")
    expected = {"engine": engine, "profile": profile, "mode": "replay", "checkpoint": "",
                "bundle_id": bundle(target, fps), **capture_binding(pack, fps)}
    require(type(record.get("run")) is int and record["run"] == run
            and record.get("target_fps", FPS) == fps and all(record.get(key) == value for key, value in expected.items()),
            "Replay receipt does not match the selected pair, workload, application or mode")
    require_capture_window(record, *window, label="Replay")
    proof = footprint_proof(out, target, profile)
    build_keys = ("executable_sha256", "build_receipt_sha256", "codesign_resources_sha256")
    proof.update({key: installed[key] for key in build_keys})
    require(all(record.get(key) == value for key, value in proof.items()),
            "Replay receipt changed installation, build, image gate or device session")
    evidence.update(proof)

    remote = record["session"]
    if engine == "rust":
        require(type(remote) is str and str(uuid.UUID(remote)) == remote, "Invalid Rust replay run ID")
    else:
        require(type(remote) is str and UE_ID.fullmatch(remote), "Invalid UE replay session ID")
    # Checkpoint sessions may be reused between Rust checkpoint files, but none
    # may be reused as a replay or as another replay's application session.
    for root in ("replays", "captures"):
        for other in (out / root).glob(f"*/{engine}/*/capture.json"):
            if other != receipt:
                other_remote = json_read(other).get("session")
                require(not isinstance(other_remote, str) or other_remote.lower() != remote.lower(),
                        f"{engine} application session reused across captures")

    raw_path = directory / ("report.json" if engine == "rust" else "session.json")
    evidence["report_sha256"] = file_hash(raw_path)
    require(evidence["report_sha256"] == record.get("report_sha256"), "Replay app report hash differs")
    report = json_read(raw_path)
    if engine == "rust":
        rust_report(report, profile, remote, pack, "replay", fps)
    else:
        ue_report(report, profile, "", remote, installed, pack, fps)
        evidence["game_ticks_sha256"] = file_hash(directory / "game-ticks.csv")
        require(evidence["game_ticks_sha256"] == record.get("game_ticks_sha256"), "UE game ticks hash differs")
    summary = footprint.summarize(report, engine, pack[1]["render_config"]["duration_s"])
    require(summary["status"] == "AVAILABLE", summary.get("reason"))
    require(record.get("footprint") == summary, "Replay footprint receipt differs from the raw sample verification")
    return report, record, {"session": remote, "bundle_id": record["bundle_id"], "evidence_sha256": evidence, **summary}


def footprint_pair(args, pack):
    out, profile, fps, run = args.out, args.profile, args.fps, args.run
    result = {"schema": footprint.PAIR_SCHEMA, "footprint_protocol": footprint.SCHEMA,
              "diagnostic": "sampled_app_process_physical_footprint", "profile": profile, "run": run,
              "target_fps": fps, **capture_binding(pack, fps)}
    try:
        require_replay_gate(out, profile, pack, fps)
        window = capture_window(out, pack, fps)
        sides = {}
        for engine in ("rust", "unreal"):
            try:
                sides[engine] = footprint_replay(out, profile, engine, run, pack, fps, window)
            except (AttributeError, IndexError, KeyError, OSError, OverflowError, TypeError, ValueError) as error:
                raise ValueError(f"{engine}: {error}") from error
        rust, rust_record, rust_summary = sides["rust"]
        unreal, unreal_record, unreal_summary = sides["unreal"]
        require(utc(rust_record["finished_utc"]) <= utc(unreal_record["started_utc"])
                or utc(unreal_record["finished_utc"]) <= utc(rust_record["started_utc"]),
                "Paired replays overlap within the physical-device session")
        result.update(status="AVAILABLE", rust=rust_summary, unreal=unreal_summary,
                      **footprint.pair_skew(rust, unreal))
    except (AttributeError, IndexError, KeyError, OSError, OverflowError, TypeError, ValueError, struct.error) as error:
        result.update(status="UNAVAILABLE", reason=str(error))
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0 if result["status"] == "AVAILABLE" else 2


def gate(args, pack):
    fps = args.fps
    ids = checkpoint_ids(pack[1])
    if args.checkpoint != "all":
        require(args.checkpoint in ids, "Checkpoint is not in this pack")
        ids = [args.checkpoint]
    directory = args.out / "gates" / args.profile
    directory.mkdir(parents=True, exist_ok=True)
    start_end = capture_window(args.out, pack, fps)
    results = {}
    evidence = {}
    seen = {"rust": set(), "unreal": set()}
    ue_sessions = set()
    builds, reuse = gate_builds(args.out, args.profile, pack, fps)
    for checkpoint in ids:
        try:
            paths, evidence[checkpoint] = checkpoint_pair(args.out, args.profile, checkpoint, pack, fps,
                                                          builds, reuse, start_end, seen, ue_sessions)
            results[checkpoint] = score_checkpoint(paths, pack)
        except (KeyError, OSError, TypeError, ValueError, struct.error) as error:
            results[checkpoint] = {"status": "UNAVAILABLE", "reason": str(error)}

    passed = all(data["status"] == "PASS" for data in results.values())
    output = directory / f"{args.checkpoint}.json"
    write_json(output, {
        "status": "PASS" if passed else "FAIL", "profile": args.profile, "checkpoints": results,
        **capture_binding(pack, fps), "comparison": "native_viewport_image_diagnostic",
        "executables": {engine: build["executable_sha256"] for engine, build in builds.items()},
        "evidence_sha256": evidence,
        "comparative_timing": "unavailable_without_matched_instruments_traces",
    })
    if args.checkpoint == "all" and passed:
        write_json(output.with_suffix(".sha256.json"), {"gate_sha256": file_hash(output)})
    print(output)
    return 0 if passed else 2


def v2_paths(out, engine, checkpoint):
    root = ("captures-v2", "forward", engine)
    cp = root + (checkpoint,)
    report = (root + ("CP01", "report.json")) if engine == "rust" else (cp + ("session.json",))
    return cp, report


def v2_output_directory(out, category, *parts):
    directory = out / category
    directory.mkdir(mode=0o700, exist_ok=True)
    directory = geometry_mask.checked_path(out, category, directory=True)
    for part in parts:
        (directory / part).mkdir(mode=0o700, exist_ok=True)
        directory = geometry_mask.checked_path(directory, part, directory=True)
    return directory


def v2_file(out, parts, inventory):
    path = geometry_mask.checked_path(out, *parts)
    relative = "/".join(parts)
    sha = file_hash(path)
    require(inventory.setdefault(relative, sha) == sha, f"{relative}: evidence changed during verification")
    return path, sha


def v2_session(out, pack, fps, inventory):
    path, sha = v2_file(out, ("device-session.json",), inventory)
    session = geometry_mask.strict_json(path)
    require(type(session.get("target_fps", FPS)) is int, "Invalid session frame pace")
    return session, sha, capture_window(out, pack, fps)


def v2_install(out, target, pack, fps, session, window, inventory):
    parts = ("installs", target)
    path, sha = v2_file(out, parts + ("installed.json",), inventory)
    install = geometry_mask.strict_json(path)
    preflight_path, _ = v2_file(out, parts + ("preflight.json",), inventory)
    install_command, _ = v2_file(out, parts + ("001-install.command.json",), inventory)
    install_raw, _ = v2_file(out, parts + ("001-install.json",), inventory)
    command = geometry_mask.strict_json(install_command)
    receipt = geometry_mask.strict_json(install_raw)
    require(install == geometry_mask.strict_json(preflight_path),
            "Installed build differs from its signed preflight")
    argv = command.get("argv")
    require(isinstance(argv, list) and len(argv) == 12
            and argv[:8] == BASE + ["install", "app", install["app"], "--device", session["device_udid"]]
            and argv[8] == "--timeout" and isinstance(argv[9], str) and argv[9].isdigit()
            and 1 <= int(argv[9]) <= 179 and argv[10] == "--json-output"
            and Path(argv[11]).is_absolute() and Path(argv[11]).parts[-3:] == parts + ("001-install.json",),
            "Install command does not bind this archived app to the authorized device")
    at = utc(command["started_utc"])
    require(window[0] <= at < window[1], "Install occurred outside the authorized device window")
    info = receipt["info"]
    require(info.get("outcome") == "success" and info.get("commandType") == "devicectl.device.install.app"
            and info.get("arguments") == argv[1:]
            and [row.get("bundleID") for row in receipt["result"]["installedApplications"]] == [install["bundle_id"]],
            "Missing successful devicectl install receipt for this build")
    for key in ("executable_sha256", "build_receipt_sha256", "codesign_resources_sha256"):
        require(isinstance(install.get(key), str) and geometry_mask.SHA256.fullmatch(install[key]),
                f"Invalid install {key}")
    app = Path(install["app"])
    build_path = Path(install["build_receipt"])
    require(app.is_absolute() and app.resolve() == app
            and build_path.is_absolute() and build_path.resolve() == build_path,
            "Build archive and receipt must use canonical paths")
    geometry_mask.checked_path(build_path.parent, build_path.name)
    geometry_mask.checked_path(app.parent, app.name, directory=True)
    geometry_mask.checked_path(app, "_CodeSignature", "CodeResources")
    plist = geometry_mask.checked_path(app, "Info.plist")
    info = plistlib.loads(plist.read_bytes())
    require(info.get("CFBundleIdentifier") == install["bundle_id"]
            and info.get("CFBundleSupportedPlatforms") == ["iPhoneOS"]
            and isinstance(info.get("CFBundleExecutable"), str)
            and re.fullmatch(r"[A-Za-z0-9_-]+", info["CFBundleExecutable"]),
            "Archived app identity differs from install")
    geometry_mask.checked_path(app, info["CFBundleExecutable"])
    require(installed_build(out, target, pack, fps) == install, "Installed build identity changed")
    return install, sha, at


def v2_rust_report(report, profile, remote, pack, fps):
    require(str(uuid.UUID(remote)) == remote, "Invalid Rust geometry session UUID")
    rust_report(report, profile, remote, pack, "checkpoints", fps)
    manifest = pack[1]
    size = render_size(manifest)
    clear = manifest["render_config"]["clear_color"][:3]
    instance_count = sum(row["count"] for row in manifest["instances"])
    previous = 0
    result = {}
    for row in report["checkpoints"]:
        checkpoint = row["id"]
        observed = row["observed_render_profile"]
        frame_format = row["metal_pixel_format_raw"]
        require(observed.get("tone_mapping_engine_reported") is False
                and type(frame_format) is int and frame_format == 81
                and type(observed.get("drawable_metal_pixel_format_raw")) is int
                and observed["drawable_metal_pixel_format_raw"] == frame_format
                and type(observed.get("registered_nodes")) is int
                and observed["registered_nodes"] == len(manifest["nodes"])
                and type(observed.get("manifest_instance_group_entries")) is int
                and observed["manifest_instance_group_entries"] == instance_count,
                f"Rust {checkpoint}: missing v2 drawable, tone mapping or geometry evidence")
        rows = geometry_mask.frame_rows(row.get("geometry_mask"), "rust", checkpoint, size, clear,
                                        previous=previous, viewport=row)
        result[checkpoint] = rows
        previous = rows[-1]["frame_index"]
    return result


def v2_ue_report(report, profile, checkpoint, remote, installed, pack, fps):
    require(UE_ID.fullmatch(remote), "Invalid UE geometry session ID")
    ue_report(report, profile, checkpoint, remote, installed, pack, fps)
    manifest = pack[1]
    groups = {row["id"]: row["count"] for row in manifest["instances"]}
    nodes = [row for row in manifest["nodes"] if row["visible"]]
    numeric = {"tonemapper_gamma_cvar": -1, "lut_tonemapping_method_cvar": 0,
               "lut_sdr_eotf_cvar": 0, "pre_exposure_override_cvar": 1,
               "hdr_output_cvar": 0, "requested_frame_pace": fps, "vsync_cvar": 1,
               "screenshot_delegate_cvar": 1, "scene_component_nodes": len(nodes),
               "source_instances": sum(groups.get(row.get("instance_group_id"), 0) for row in nodes)}
    for name, value in numeric.items():
        require(type(report.get(name)) in (int, float) and report[name] == value,
                f"UE {checkpoint}: invalid {name}")
    for name in ("aligned_background_draw_submitted", "checkpoint_capture_requested",
                 "checkpoint_capture_callback_received", "requested_frame_pace_supported",
                 "requested_frame_pace_set"):
        require(report.get(name) is True, f"UE {checkpoint}: missing {name}")
    return geometry_mask.frame_rows(report.get("geometry_mask"), "unreal", checkpoint, render_size(manifest),
                                    manifest["render_config"]["clear_color"][:3])


def v2_png_hash(path, size):
    require(path.is_file() and not path.is_symlink() and 32 < path.stat().st_size < 32 * 1024**2,
            f"{path.name}: empty or excessive geometry PNG")
    return png_hash(path, size)


def validate_v2_capture(out, engine, profile, checkpoint, pack, fps, install, session_sha, window, inventory,
                        rust_report_data=None):
    installed, install_sha, installed_at = install
    cp, report_parts = v2_paths(out, engine, checkpoint)
    receipt_path, _ = v2_file(out, cp + ("capture.json",), inventory)
    record = geometry_mask.strict_json(receipt_path)
    require(record["engine"] == engine and record["profile"] == profile
            and record["checkpoint"] == checkpoint and record["mode"] == "checkpoints"
            and record.get("coverage_protocol") == geometry_mask.PROTOCOL
            and record.get("comparative_timing") == geometry_mask.TIMING
            and type(record.get("target_fps", FPS)) is int and matches_capture_binding(record, pack, fps)
            and record["session_sha256"] == session_sha and record["install_sha256"] == install_sha
            and all(record[key] == installed[key] for key in
                    ("executable_sha256", "build_receipt_sha256", "codesign_resources_sha256")),
            f"{engine} {checkpoint}: geometry capture identity differs from its install or session")
    require_capture_window(record, *window, label=f"{engine} {checkpoint}")
    require(installed_at <= utc(record["started_utc"]), f"{engine} {checkpoint}: captured before installation")
    report_path, report_sha = v2_file(out, report_parts, inventory)
    # The original absolute path may have a different root when a complete saved
    # session is archived. Only the exact protocol-relative file can supply data.
    reported = Path(record["report"])
    require(reported.is_absolute() and ".." not in reported.parts
            and reported.parts[-len(report_parts):] == report_parts and record["report_sha256"] == report_sha,
            f"{engine} {checkpoint}: geometry report path or hash differs")
    remote = record["session"]
    if engine == "rust":
        if rust_report_data is None:
            all_rows = v2_rust_report(geometry_mask.strict_json(report_path), profile, remote, pack, fps)
            rust_report_data = (remote, report_sha, all_rows)
        require(rust_report_data[:2] == (remote, report_sha), "Rust geometry capture changed session or report")
        rows = rust_report_data[2][checkpoint]
    else:
        rows = v2_ue_report(geometry_mask.strict_json(report_path), profile, checkpoint, remote, installed, pack, fps)
    expected = record["frames_sha256"]
    require(isinstance(expected, dict) and set(expected) == set(geometry_mask.ROLES)
            and record["png_sha256"] == expected["viewport"], "Incomplete frame digests in geometry capture receipt")
    paths = {}
    for row in rows:
        role = row["role"]
        parts = cp + (f"{role}.png",)
        path = geometry_mask.checked_path(out, *parts)
        sha = v2_png_hash(path, render_size(pack[1]))
        relative = "/".join(parts)
        require(inventory.setdefault(relative, sha) == sha, f"{relative}: evidence changed during verification")
        require(sha == row["sha256"] == expected[role], f"{engine} {checkpoint}: {role} PNG hash mismatch")
        paths[role] = path
    return paths, record, rust_report_data


def pull_v2_frames(dev, app_id, remote_dir, rows, directory, size):
    files = {}
    for row in rows:
        role = row["role"]
        destination = directory / f"{role}.png"
        require(not destination.exists() and not destination.is_symlink(), "Geometry image destination already exists")
        dev.copy(app_id, f"{remote_dir}/{row['file']}", destination)
        sha = v2_png_hash(destination, size)
        require(sha == row["sha256"], f"{role} PNG differs from the application report")
        files[role] = sha
    return files


def capture_v2(dev, args, pack):
    engine, profile, checkpoint, fps = args.engine, args.profile, args.checkpoint, args.fps
    require(not (args.out / "rust-reuse.json").exists() and not (args.out / "rust-reuse.json").is_symlink(),
            "Geometry v2 requires a newly installed session without reused captures")
    inventory = {}
    session, session_sha, window = v2_session(args.out, pack, fps, inventory)
    install = v2_install(args.out, "rust" if engine == "rust" else profile, pack, fps, session, window, inventory)
    installed, install_sha, _ = install
    app_id = installed["bundle_id"]
    root = v2_output_directory(args.out, "captures-v2", profile, engine)
    directory = root / checkpoint
    directory.mkdir(mode=0o700, exist_ok=False)
    dev.out = directory
    started = now()
    size = render_size(pack[1])
    if engine == "rust":
        report_path = root / "CP01" / "report.json"
        if checkpoint == "CP01":
            remote = str(uuid.uuid4())
            remote_dir = f"Documents/unreal-ios/{remote}"
            cmd_args = rust_args(profile, remote, "checkpoints", pack[0], fps) + ["--coverage", "geometry-v2"]
            with dev.launch(app_id, cmd_args, 90) as (process, log):
                wait_rust_report(dev, app_id, remote, f"{remote_dir}/report.json", report_path, process, log, 82)
            rows = v2_rust_report(geometry_mask.strict_json(report_path), profile, remote, pack, fps)[checkpoint]
        else:
            _, record, rust_data = validate_v2_capture(args.out, engine, profile, "CP01", pack, fps, install,
                                                       session_sha, window, inventory)
            require(utc(record["finished_utc"]) <= started, "Rust CP01 receipt is newer than this capture")
            remote, _, groups = rust_data
            remote_dir = f"Documents/unreal-ios/{remote}"
            rows = groups[checkpoint]
    else:
        report_path = directory / "session.json"
        before = dev.sessions(app_id)
        command = [f"-BenchCheckpoint={checkpoint}", "-BenchGeometryMaskV2"]
        with dev.launch(app_id, command, 55) as (process, log):
            remote = wait_new_session(dev, app_id, before, process, log)
            remote_dir = f"{UE_ROOT}/{remote}"
            wait_report(dev, app_id, f"{remote_dir}/session.json", report_path, process, log, 27)
        rows = v2_ue_report(geometry_mask.strict_json(report_path), profile, checkpoint, remote, installed, pack, fps)
    hashes = pull_v2_frames(dev, app_id, remote_dir, rows, directory, size)
    receipt = {
        "engine": engine, "profile": profile, "mode": "checkpoints", "checkpoint": checkpoint,
        "session": remote, **capture_binding(pack, fps), "coverage_protocol": geometry_mask.PROTOCOL,
        "executable_sha256": installed["executable_sha256"], "build_receipt_sha256": installed["build_receipt_sha256"],
        "codesign_resources_sha256": installed["codesign_resources_sha256"], "install_sha256": install_sha,
        "session_sha256": session_sha, "started_utc": started.isoformat(), "finished_utc": now().isoformat(),
        "report": str(report_path), "report_sha256": file_hash(report_path),
        "png_sha256": hashes["viewport"], "frames_sha256": hashes, "comparative_timing": geometry_mask.TIMING,
    }
    require_capture_window(receipt, *window)
    require(utc(receipt["finished_utc"]) < dev.deadline, "Device deadline elapsed during geometry collection")
    write_json(directory / "capture.json", receipt)
    print(directory / "capture.json")


def v2_tool_sources():
    sources = (Path(__file__), Path(geometry_mask.__file__), Path(image_compare.__file__),
               Path(sys.modules["scenes"].__file__), Path(geometry_resolve.__file__))
    return {path.name: file_hash(path) for path in sources}


V2_ERRORS = (AttributeError, KeyError, OSError, OverflowError, TypeError, ValueError, struct.error)


def verify_v2_pin(args, pack, output, pin_path):
    gate_document = geometry_mask.strict_json(output)
    pin = geometry_mask.strict_json(pin_path)
    require(pin == {"gate_sha256": file_hash(output), "evidence_sha256": gate_document["evidence_sha256"]},
            "Geometry gate document differs from its pin")
    require(gate_document["comparison"] == geometry_mask.COMPARE and gate_document["replay_eligible"] is False
            and gate_document["target_fps"] == args.fps and matches_capture_binding(gate_document, pack, args.fps)
            and gate_document["tool_source_sha256"] == v2_tool_sources(),
            "Pinned gate refers to a different tool, workload or frame pace")
    expected_files = {("device-session.json",)}
    for target in ("rust", args.profile):
        expected_files.update(("installs", target, name) for name in
                              ("installed.json", "preflight.json", "001-install.json", "001-install.command.json"))
    for checkpoint in geometry_mask.CHECKPOINTS:
        for engine in ("rust", "unreal"):
            cp, report = v2_paths(args.out, engine, checkpoint)
            expected_files.add(report)
            expected_files.add(cp + ("capture.json",))
            expected_files.update(cp + (f"{role}.png",) for role in geometry_mask.ROLES)
    evidence = gate_document["evidence_sha256"]
    require(isinstance(evidence, dict), "Invalid geometry pin inventory")
    available = {tuple(key.split("/")) for key in evidence}
    require(available <= expected_files, "Unexpected path in geometry pin")
    if gate_document["status"] == "PASS":
        require(available == expected_files, "Passing geometry pin inventory is incomplete")
    for parts in sorted(available):
        path = geometry_mask.checked_path(args.out, *parts)
        require(file_hash(path) == evidence["/".join(parts)], f"Reference changed: {'/'.join(parts)}")
    if gate_document["builds"]:
        session, _, window = v2_session(args.out, pack, args.fps, {})
        for engine, target in (("rust", "rust"), ("unreal", args.profile)):
            install, _, _ = v2_install(args.out, target, pack, args.fps, session, window, {})
            require(gate_document["builds"][engine] == v2_public_build(install), "Pinned build changed")
    print(output)
    return 0 if gate_document["status"] == "PASS" else 2


def v2_public_build(install):
    return {key: install[key] for key in ("executable_sha256", "build_receipt_sha256", "codesign_resources_sha256")}


def gate_v2(args, pack):
    out = args.out
    require(not (out / "rust-reuse.json").exists() and not (out / "rust-reuse.json").is_symlink(),
            "Geometry v2 cannot use adopted Rust captures")
    if args.verify_pin:
        output = geometry_mask.checked_path(out, "gates-v2", "forward", "all.json")
        pin_path = geometry_mask.checked_path(out, "gates-v2", "forward", "all.sha256.json")
        return verify_v2_pin(args, pack, output, pin_path)
    directory = v2_output_directory(out, "gates-v2", "forward")
    output = directory / "all.json"
    pin_path = directory / "all.sha256.json"
    require(not any(path.exists() or path.is_symlink() for path in (output, pin_path)),
            "Geometry gate output or pin already exists")
    fps = args.fps
    minimum = pack[1]["unreal_ios"]["minimum_checkpoint_foreground"]
    size = render_size(pack[1])
    clear = pack[1]["render_config"]["clear_color"][:3]
    inventory = {}
    result = {}
    installs = {}
    problem = None
    try:
        session, session_sha, window = v2_session(out, pack, fps, inventory)
        installs = {engine: v2_install(out, target, pack, fps, session, window, inventory)
                    for engine, target in (("rust", "rust"), ("unreal", args.profile))}
    except V2_ERRORS as error:
        problem = str(error)
    seen = {engine: ({}, {}) for engine in installs}
    calibrated = set()
    ue_sessions = set()
    rust_data = None
    rust_first_finished = None
    for checkpoint in geometry_mask.CHECKPOINTS:
        diagnostics = {}
        viewports = {}
        if problem is not None:
            result[checkpoint] = {"status": "UNAVAILABLE", "reason": problem}
            continue
        for engine, install in installs.items():
            try:
                paths, record, rust_data = validate_v2_capture(out, engine, args.profile, checkpoint, pack, fps,
                                                               install, session_sha, window, inventory, rust_data)
                if engine == "unreal":
                    remote = record["session"].lower()
                    require(remote not in ue_sessions, "UE geometry session reused across checkpoints")
                    ue_sessions.add(remote)
                elif checkpoint == "CP01":
                    rust_first_finished = utc(record["finished_utc"])
                else:
                    require(rust_first_finished is not None and rust_first_finished <= utc(record["started_utc"]),
                            "Rust geometry capture did not follow its shared CP01 launch")
                buffers = {}
                known_files, known_pixels = seen[engine]
                for role, path in paths.items():
                    buffer = geometry_mask.decode_rgb(path, size)
                    buffers[role] = buffer
                    for known, sha in ((known_files, record["frames_sha256"][role]),
                                       (known_pixels, geometry_mask.pixel_hash(buffer))):
                        require(known.setdefault(sha, checkpoint) == checkpoint,
                                f"{engine}: {role} frame repeated across checkpoints")
                    if role == "viewport":
                        viewports[engine] = path
                if engine == "unreal":
                    _, parts = v2_paths(out, engine, checkpoint)
                    report_path, _ = v2_file(out, parts, inventory)
                    geometry_resolve.require_ue_path(geometry_mask.strict_json(report_path))
                diagnostics[engine] = geometry_resolve.measure(
                    buffers, size, clear, unreal=engine == "unreal", calibrate=checkpoint == "CP01",
                    calibrated=engine in calibrated)
                del buffers
                if checkpoint == "CP01":
                    calibrated.add(engine)
            except V2_ERRORS as error:
                diagnostics[engine] = {"status": "UNAVAILABLE", "reason": str(error),
                                       **getattr(error, "diagnostics", {})}
        if len(viewports) != 2:
            result[checkpoint] = {"status": "UNAVAILABLE", "coverage": diagnostics}
            continue
        try:
            structure = image_compare.compare_images(viewports["unreal"], viewports["rust"],
                                                     ssim_threshold=geometry_mask.SSIM,
                                                     min_tile_ssim=geometry_mask.TILE_SSIM, max_coverage_delta=1.0)
            if any(row.get("status") == "UNAVAILABLE" for row in diagnostics.values()):
                structure_pass = structure["status"] == "PASS"
                score = {"status": "UNAVAILABLE" if structure_pass else "FAIL", "structure_pass": structure_pass,
                         "ssim": structure["ssim"], "min_tile_ssim": structure["min_tile_ssim"],
                         "checks": {"structure": structure["status"], "coverage": "UNAVAILABLE"},
                         "failed_checks": [] if structure_pass else ["structure"], "unavailable_checks": ["coverage"]}
            else:
                score = geometry_resolve.decision(structure, diagnostics["rust"], diagnostics["unreal"])
            result[checkpoint] = {**score, "coverage": diagnostics}
        except V2_ERRORS as error:
            result[checkpoint] = {"status": "UNAVAILABLE", "reason": str(error), "coverage": diagnostics}
    passed = all(row["status"] == "PASS" for row in result.values())
    write_json(output, {
        "status": "PASS" if passed else "FAIL", "profile": args.profile, "target_fps": fps,
        **capture_binding(pack, fps), "comparison": geometry_mask.COMPARE,
        "coverage_protocol": geometry_mask.PROTOCOL, "comparative_timing": geometry_mask.TIMING,
        "method": {"structure": "native UE reference and Rust candidate sRGB viewport only",
                   "coverage": {"rust": geometry_resolve.RUST_MODEL, "unreal": geometry_resolve.UE_MODEL,
                                "aggregation": "full-image conservative opacity-weighted bounds",
                                "acceptance": "both minimums and delta must pass at their worst bounds",
                                "unreal_attachment_samples": "configured_4_actual_unobserved"},
                   "calibration": "CP01 aligned 8x8 unique pure sky and stationary opaque foreground",
                   "restoration": "exact decoded RGB", "quantization_code_tolerance": geometry_mask.QUANTIZATION_CODES},
        "thresholds": {"ssim_min": geometry_mask.SSIM, "tile_ssim_min": geometry_mask.TILE_SSIM,
                       "coverage_delta_max": geometry_mask.MAX_DELTA, "coverage_min": minimum},
        "replay_eligible": False, "checkpoints": result, "evidence_sha256": inventory,
        "tool_source_sha256": v2_tool_sources(),
        "builds": {engine: v2_public_build(details[0]) for engine, details in installs.items()},
    })
    write_json(pin_path, {"gate_sha256": file_hash(output), "evidence_sha256": inventory})
    print(output)
    return 0 if passed else 2


class GeometryMaskFlag(argparse.Action):
    def __init__(self, option_strings, dest, **kwargs):
        super().__init__(option_strings, dest, nargs=0, default=False, **kwargs)

    def __call__(self, parser, namespace, values, option_string=None):
        if getattr(namespace, self.dest):
            parser.error("Duplicate --geometry-mask-v2")
        setattr(namespace, self.dest, True)


def parser(*, trace_options=False):
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=not trace_options)
    cli.add_argument("--packs", type=Path, required=True)
    cli.add_argument("--fps", type=int, choices=FPS_CHOICES, default=FPS,
                     help="Target pace. 30 Hz requires its own session and matching UE build")
    cli.add_argument("--density", choices=DENSITIES, default="1x",
                     help="Select the explicitly declared U03 pack density")
    cli.add_argument("--out", type=Path, required=True, help="Local scratch directory unique to this device session")
    cli.add_argument("--udid", help="The one authorized physical iPhone's explicit UDID")
    cli.add_argument("--started-at", help="UTC time recorded immediately before the first device command")
    cli.add_argument("--deadline", help="Absolute UTC deadline for this session")
    actions = cli.add_subparsers(dest="action", required=True)
    adopt = actions.add_parser("adopt-rust", help="Copy an unchanged validated Rust baseline into a new sibling session")
    adopt.add_argument("--source-out", type=Path, required=True)
    for name in ("preflight", "install"):
        cmd = actions.add_parser(name)
        cmd.add_argument("--target", choices=("rust", *PROFILE), required=True)
        cmd.add_argument("--app", type=Path, required=True)
        cmd.add_argument("--build", type=Path, help="UE build.json; Rust finds the XCArchive receipt")
        cmd.add_argument("--team", required=True)
        cmd.add_argument("--require-exact-ifc", action="store_true",
                         help="Bind this aligned IFC UE build to exact cooked vertices, indices, and background submission")
    pair = actions.add_parser("footprint-pair", help="Validate a saved footprint replay pair entirely offline")
    pair.add_argument("--profile", choices=PROFILE, required=True)
    pair.add_argument("--run", type=int, choices=(1, 2, 3), required=True)
    v2 = actions.add_parser("gate-v2", allow_abbrev=False, help="Validate the complete U03 geometry coverage session offline")
    v2.add_argument("--profile", choices=("forward",), required=True)
    v2.add_argument("--checkpoint", choices=("all",), required=True)
    v2.add_argument("--verify-pin", action="store_true", help="Verify an existing gate pin and its referenced evidence")
    for name in ("checkpoint", "gate", "replay"):
        cmd = actions.add_parser(name, allow_abbrev=name != "checkpoint" and not trace_options)
        cmd.add_argument("--profile", choices=PROFILE, required=True)
        if name != "gate":
            cmd.add_argument("--engine", choices=("rust", "unreal"), required=True)
        if name != "replay":
            cmd.add_argument("--checkpoint", default=None if name == "checkpoint" else "CP01")
            if name == "checkpoint":
                cmd.add_argument("--geometry-mask-v2", action=GeometryMaskFlag,
                                 help="Capture four independently bound background controls")
        else:
            cmd.add_argument("--run", type=int, choices=(1, 2, 3), required=True)
            cmd.add_argument("--start-by", help="Optional earlier UTC deadline for starting the replay app")
            cmd.add_argument("--footprint", action="store_true", help="Request task_vm_info footprint samples")
            cmd.add_argument("--trace-diagnostic", action="store_true",
                             help="Record the separately approved IFC Forward 60 diagnostic")
    return cli


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    flags = [arg.split("=", 1)[0] for arg in argv if arg.startswith("--") and arg != "--"]
    trace_options = any("--trace-diagnostic".startswith(flag) for flag in flags)
    cli = parser(trace_options=trace_options)
    args = cli.parse_args(argv)
    try:
        trace = getattr(args, "trace_diagnostic", False)
        if trace_options:
            require(trace and "--trace-diagnostic" in flags and len(flags) == len(set(flags)),
                    "Trace flags must be explicit and unique")
            import trace_capture
            trace_capture.options(args)
            require(args.out.is_dir() and not args.out.is_symlink(),
                    "Trace requires a regular existing device session directory")
        v2 = args.action == "gate-v2" or getattr(args, "geometry_mask_v2", False)
        if v2:
            require(not args.out.is_symlink(), "Geometry v2 evidence root cannot be a symlink")
        if args.action not in ("preflight", "gate", "gate-v2", "adopt-rust", "footprint-pair"):
            require(args.udid and UDID.fullmatch(args.udid) and args.started_at and args.deadline,
                    "Device operations require an explicit physical UDID, --started-at and --deadline")
            started, deadline = utc(args.started_at), utc(args.deadline)
            require(started <= now() < deadline <= started + timedelta(minutes=45),
                    "Invalid or expired 45-minute device window")
            start_by = utc(args.start_by) if args.action == "replay" and args.start_by else None
            require(start_by is None or started < start_by <= deadline and now() < start_by,
                    "Invalid or expired replay start deadline")
        pack = pack_data(args.packs, args.density)
        if args.action == "preflight":
            value, _ = preflight(args.target, args.app, args.build, args.team, pack,
                                 fps=args.fps, require_exact_ifc=args.require_exact_ifc)
            print(json.dumps(value, indent=2, sort_keys=True))
            return 0
        args.out = args.out.resolve()
        if args.action == "adopt-rust":
            return adopt_rust(args, pack)
        if v2:
            geometry_mask.require_workload(pack, args.profile)
            if args.action == "gate-v2":
                return gate_v2(args, pack)
            require(args.checkpoint in geometry_mask.CHECKPOINTS, "Geometry v2 requires an explicit valid U03 checkpoint")
        if args.action == "gate":
            return gate(args, pack)
        if args.action == "footprint-pair":
            return footprint_pair(args, pack)
        require(now() < deadline, "Device deadline elapsed during offline pack verification")
        args.udid = args.udid.upper()
        args.out.mkdir(parents=True, exist_ok=True)
        lock = args.out / "device.lock"
        if trace:
            require(not lock.is_symlink(), "Trace device lock cannot be a symlink")
        with lock.open("a") as mutex:
            try:
                fcntl.flock(mutex.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise ValueError("Another device operation in this session is still running") from error
            session = args.out / "device-session.json"
            identity = {"device_udid": args.udid, "started_utc": started.isoformat(),
                        "deadline_utc": deadline.isoformat(), "manifest_sha256": pack[0]["manifest_sha256"]}
            if args.fps != FPS or pack_variant(*pack) is not None:
                identity.update(capture_binding(pack, args.fps))
            if trace:
                require(not session.is_symlink(), "Trace device session cannot be a symlink")
            if session.is_file():
                require(json_read(session) == identity, "This directory belongs to another device, pack or deadline")
            else:
                require(args.action == "install", "Start the session by installing an approved build")
                write_json(session, identity)
            dev = Device(args.udid, deadline, args.out, start_by=start_by)
            if args.action == "install":
                install(dev, args, pack)
            elif v2:
                capture_v2(dev, args, pack)
            elif trace:
                trace_capture.run_capture(sys.modules[__name__], dev, args, pack)
            else:
                if args.action == "checkpoint" and args.checkpoint is None:
                    args.checkpoint = "CP01"
                capture(dev, args, pack, replay=args.action == "replay")
        return 0
    except (KeyError, OSError, TypeError, ValueError, subprocess.SubprocessError) as error:
        print(f"Unreal iOS device harness: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
