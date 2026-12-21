#!/usr/bin/env python3
"""Install this benchmark bundle on one explicitly named booted simulator and check real renders."""

import argparse
import hashlib
import json
from pathlib import Path
import plistlib
import shutil
import struct
from tempfile import TemporaryDirectory
import subprocess
import sys
import time
from uuid import UUID, uuid4

sys.dont_write_bytecode = True
from build import BUNDLE, ROOT, SCHEME, WORK

sys.path.insert(0, str(ROOT / "benchmarks/unity-ios/scripts/analysis"))
from image_compare import decode_png_rgba

CASES = (
    ("U01", "default", "forward", 60, "smoke", "simulator_functional"),
    ("U02", "1000", "deferred", 30, "smoke", "simulator_functional"),
    ("U02", "10000", "forward", 60, "smoke", "simulator_functional"),
    ("U02", "100000", "deferred", 30, "smoke", "simulator_functional"),
    ("U03", "1x", "forward", 60, "smoke", "simulator_functional"),
    ("U03", "dense", "deferred", 30, "smoke", "simulator_functional"),
    ("U04", "default", "forward", 60, "smoke", "simulator_functional"),
    ("U05", "default", "forward", 60, "checkpoints", "simulator_functional"),
    ("U06", "16", "forward", 60, "smoke", "simulator_functional"),
    ("U06", "64", "forward", 60, "smoke", "simulator_functional"),
    ("U06", "256", "deferred", 30, "smoke", "simulator_functional"),
    ("U07", "moderate", "forward", 60, "checkpoints", "simulator_functional"),
    ("U08", "default", "deferred", 30, "checkpoints", "simulator_functional"),
    ("U09", "1x", "forward", 60, "smoke", "simulator_functional"),
    ("U10", "1x", "deferred", 30, "smoke", "simulator_functional"),
)


def simctl(*args, check=True, **kwargs):
    return subprocess.run(["xcrun", "simctl", *(str(arg) for arg in args)], check=check, **kwargs)


def simulator(udid):
    requested = str(UUID(udid)).upper()
    listed = json.loads(simctl("list", "devices", "booted", "--json", capture_output=True).stdout)
    matches = [device for devices in listed["devices"].values() for device in devices
               if device["udid"] == requested and device["state"] == "Booted" and device["isAvailable"]]
    if len(matches) != 1:
        raise ValueError(f"Expected a single booted simulator matching {requested}")
    return requested


def expect(condition, message):
    if not condition:
        raise ValueError(message)


def wait_for_report(path, timeout=45):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if path.is_file():
            return json.loads(path.read_bytes())
        time.sleep(0.2)
    raise ValueError(f"Timed out waiting for {path}")


def check_foliage(value, shadows=True):
    expect(value["registered_masked_instances"] == 364 and value["alpha_cutoff"] == 0.5
           and value["mask_texture_px"] == [64, 64] and value["mask_texture_srgb"] is True,
           "U05: the authored mask was not registered")
    expect(value["registered_shadow_casting_nodes"] == 2
           and value["directional_cascades_requested"] == 1
           and value["directional_distance_m_requested"] == 70,
           "U05: caster or directional shadow configuration mismatch")
    expect(value["frame_stage"] == "admitted" and value["admitted_profile_revision"] > 0,
           "U05: no admitted profile evidence")
    if shadows:
        expect(value["directional_map_px_requested"] == value["directional_map_px_recorded"] == 1024
               and value["directional_casters"] == value["registered_shadow_casting_nodes"]
               and value["directional_shadow_draws"] >= value["directional_casters"],
               "U05: directional shadow draws are missing for the park or hedges")
    else:
        expect(value["directional_map_px_requested"] == value["directional_shadow_draws"] == 0
               and value["directional_map_px_recorded"] is None,
               "U05: the shadow control still recorded a shadow map")


def check_pbr(value):
    rows = value["registered_material_factors"]
    expected = {"stage": (0.0, 0.8)}
    for row, metallic in enumerate((0.0, 0.5, 1.0)):
        for column, roughness in enumerate((0.12, 0.38, 0.64, 0.90)):
            expected[f"sample_{row}_{column}"] = (metallic, roughness)
    expect(len(rows) == 13 and set(expected) == {entry["id"] for entry in rows}
           and all(abs(entry["metallic"] - expected[entry["id"]][0]) < 1e-6
                   and abs(entry["roughness"] - expected[entry["id"]][1]) < 1e-6 for entry in rows),
           "U08: the registered PBR factors differ from the authored grid")
    expect(value["base_color_texture_px"] == [2048, 2048] and value["base_color_texture_srgb"] is True
           and value["frame_nodes_drawn"] > 0, "U08: 2K sRGB PBR draws are missing")


def check_profile(observed, scene, density, profile):
    expect(observed["msaa_samples_engine_reported"] == (4 if profile == "forward" else 1),
           f"{scene}: unexpected engine-reported MSAA")
    if scene == "U05":
        check_foliage(observed["foliage"])
    if scene == "U06":
        expect(observed["local_lights_engine_reported"] == int(density), f"{scene}: local lights were dropped")
    if scene == "U08":
        check_pbr(observed["pbr"])


def checkpoint_pixels(directory, image):
    filename = image["file"]
    expect(filename == Path(filename).name, "Expected a local capture filename")
    path = directory / filename
    data = path.read_bytes()
    expect(hashlib.sha256(data).hexdigest() == image["sha256"], f"{filename}: checkpoint hash mismatch")
    expect(data[:8] == b"\x89PNG\r\n\x1a\n" and struct.unpack(">II", data[16:24]) ==
           (image["width"], image["height"]), f"{filename}: invalid PNG geometry")
    return decode_png_rgba(path)


def compare_material_images(base, control):
    expect(base[:2] == control[:2], "Material control extent differs from the original checkpoint")
    original, changed = base[2], control[2]
    differing = darkened = brightened = 0
    threshold = 8
    for offset in range(0, len(original), 4):
        red = changed[offset] - original[offset]
        green = changed[offset + 1] - original[offset + 1]
        blue = changed[offset + 2] - original[offset + 2]
        if max(abs(red), abs(green), abs(blue)) >= threshold:
            differing += 1
        luma = 54 * red + 183 * green + 19 * blue
        if luma >= threshold * 256:
            darkened += 1
        if luma <= -threshold * 256:
            brightened += 1
    return {
        "compared_pixels": base[0] * base[1], "difference_threshold_srgb_codes": threshold,
        "different_rgb_pixels": differing, "original_darker_pixels": darkened,
        "original_brighter_pixels": brightened,
    }


def check_material_control(scene, record, directory, original, base_pixels):
    control = record["material_image_control"]
    expect(control["checkpoint"] == original["id"]
           and control["encoded_frame_index"] > original["encoded_frame_index"],
           f"{scene}: the material control is not a later capture of the same checkpoint")
    if scene == "U05":
        expect(control["kind"] == "directional_shadow_disabled", "U05: wrong image control")
        check_foliage(control["foliage"], shadows=False)
    else:
        expect(control["kind"] == "uniform_sample_pbr_factors" and control["metallic"] == 0.5
               and control["roughness"] == 0.38, "U08: wrong PBR image control")
    metrics = compare_material_images(base_pixels, checkpoint_pixels(directory, control))
    metrics["checkpoint"] = original["id"]
    metrics["original_sha256"] = original["sha256"]
    metrics["control_sha256"] = control["sha256"]
    (directory / "material-image-comparison.json").write_text(json.dumps(metrics, indent=2) + "\n")
    minimum_pixels = metrics["compared_pixels"] // 1000
    if scene == "U05":
        expect(metrics["original_darker_pixels"] > minimum_pixels
               and metrics["original_darker_pixels"] > metrics["original_brighter_pixels"],
               f"U05: directional shadow coverage missing from original checkpoint: {metrics}")
    else:
        expect(metrics["different_rgb_pixels"] > minimum_pixels,
               f"U08: flattening the PBR factors had no substantial image effect: {metrics}")


def check_case(case, record, directory):
    scene, density, profile, fps, mode, expected = case
    identity = record["scene"], record["density"], record["profile"], record["target_fps"], record["mode"]
    expect(identity == case[:5] and record["platform"] == "ios_simulator", f"Unexpected run identity: {identity}")
    expect(record["status"] == expected, f'{scene} {mode}: {record["status"]}: {record.get("error")}')
    check_profile(record["observed_render_profile"], scene, density, profile)
    if mode == "smoke":
        expect(record["host_present_calls"] > 0 and record["engine_encoded_frames"] > 0, f"{scene}: no rendered frames")
        if scene == "U02":
            expect(record["engine_instances_last_frame"] == int(density), f"{scene}: no rendered instances")
        if scene == "U09":
            expect(record["camera_oracle"]["t22_eye"] == [-21, 18, -28], f"{scene}: cut pose mismatch")
        return
    expect(record["checkpoint_kind"] == "resolved_drawable_srgb8", f"{scene}: checkpoint was not a drawable capture")
    expected_ids = {"U05": ["CP01", "CP02", "CP03"], "U08": ["CP01", "CP02"]}.get(scene, ["CP01"])
    expect([cp["id"] for cp in record["checkpoints"]] == expected_ids, f"{scene}: wrong checkpoint sequence")
    hashes = set()
    for checkpoint in record["checkpoints"]:
        if scene in ("U05", "U08"):
            check_profile(checkpoint["observed_render_profile"], scene, density, profile)
            hashes.add(checkpoint["sha256"])
        width, height, rgba = checkpoint_pixels(directory, checkpoint)
        pixels = {rgba[4 * (y * width + width // 2):4 * (y * width + width // 2) + 3]
                  for y in range(0, height, max(1, height // 50))}
        expect(len(pixels) > 1, f"{scene}: rendered checkpoint has a uniform center scanline")
    if scene == "U08":
        expect(any(cp["observed_render_profile"]["pbr"]["frame_nodes_drawn"] == 13 for cp in record["checkpoints"]),
               "U08: no captured frame included all 12 samples and the floor")
    if scene in ("U05", "U08"):
        expect(len(hashes) == len(expected_ids), f"{scene}: distinct camera views produced identical captures")
        check_material_control(scene, record, directory, checkpoint, (width, height, rgba))


def check_bundle(app):
    with (app / "Info.plist").open("rb") as stream:
        info = plistlib.load(stream)
    expect(info["CFBundleIdentifier"] == BUNDLE and info["CFBundleSupportedPlatforms"] == ["iPhoneSimulator"]
           and (app / SCHEME).is_file(), "Expected the Rust simulator benchmark app")


def negative_material_fixtures(app, destination):
    source_assets = app / "GeneratedAssets"
    assets = destination / "GeneratedAssets"
    assets.mkdir()
    index = json.loads((source_assets / "index.json").read_bytes())
    entries = {(entry["scene"], entry["density"]): entry for entry in index["scenes"]}

    cases = (
        ("U05", "unknown-feature", "unsupported", "future_material_shader"),
        ("U08", "unknown-shader", "unsupported", "unrecognized_brdf"),
        ("U05", "bad-cutoff", "failed", "alpha mask requires Lambert or PBR and a cutoff"),
        ("U08", "missing-roughness", "failed", "PBR requires metallic and roughness"),
    )
    fixture_index = {"suite": index["suite"], "scenes": []}
    for scene, density, _, _ in cases:
        original = entries[scene, "default"]
        manifest = json.loads((source_assets / f"{scene}_default" / "manifest.json").read_bytes())
        manifest["density_label"] = density
        if density == "unknown-feature":
            manifest["unreal_ios"]["required_features"].append("future_material_shader")
        elif density == "unknown-shader":
            manifest["materials"][0]["shader_model"] = "unrecognized_brdf"
        elif density == "bad-cutoff":
            next(mat for mat in manifest["materials"] if mat["id"] == "leaves")["alpha_cutoff"] = 0
        elif density == "missing-roughness":
            del manifest["materials"][0]["roughness"]
        fixture = assets / f"{scene}_{density}"
        fixture.mkdir()
        data = json.dumps(manifest, sort_keys=True).encode("utf-8")
        (fixture / "manifest.json").write_bytes(data)
        fixture_index["scenes"].append({
            "scene": scene, "density": density, "manifest": f"{scene}/{density}/manifest.json",
            "manifest_sha256": hashlib.sha256(data).hexdigest(), "replay_sha256": original["replay_sha256"],
        })
    (assets / "index.json").write_text(json.dumps(fixture_index) + "\n")
    return cases, fixture_index


def launch_case(udid, container, reports, smoke_id, scene, density, profile, fps, mode):
    run_id = f"{scene.lower()}-{density}-{mode}-{smoke_id}"
    run_dir = container / "Documents" / "unreal-ios" / run_id
    simctl("launch", "--terminate-running-process", udid, BUNDLE,
           "--scene", scene, "--density", density, "--profile", profile, "--target-fps", fps,
           "--mode", mode, "--run-id", run_id)
    record = wait_for_report(run_dir / "report.json")
    preserved = reports / run_id
    shutil.copytree(run_dir, preserved)
    return record, preserved


def check_negative_materials(app, udid, reports, smoke_id):
    # Use a disposable copy of the already-built simulator bundle. The original app and
    # its 15 workloads remain byte-for-byte intact. These fixtures must refuse before loading assets.
    with TemporaryDirectory(prefix="negative-materials-", dir=WORK) as scratch:
        fixture_app = Path(scratch) / app.name
        shutil.copytree(app, fixture_app, ignore=shutil.ignore_patterns("GeneratedAssets"))
        cases, index = negative_material_fixtures(app, fixture_app)
        fixture_reports = reports / "negative-materials"
        shutil.copytree(fixture_app / "GeneratedAssets", fixture_reports / "fixtures")
        try:
            simctl("install", udid, fixture_app)
            container = Path(simctl("get_app_container", udid, BUNDLE, "data",
                                    capture_output=True, text=True).stdout.strip())
            for case, entry in zip(cases, index["scenes"], strict=True):
                scene, density, expected, reason = case
                record, _ = launch_case(udid, container, fixture_reports, smoke_id, scene, density,
                                        "forward", 60, "smoke")
                expect(record["status"] == expected and record["manifest_sha256"] == entry["manifest_sha256"]
                       and record["scene"] == scene and record["density"] == density
                       and record["platform"] == "ios_simulator" and "observed_render_profile" not in record,
                       f"{scene}/{density}: expected {expected} before rendering, got {record}")
                if expected == "unsupported":
                    expect(record["unsupported_features"] == [reason], f"{scene}/{density}: wrong unsupported feature")
                else:
                    expect(reason in record["error"], f"{scene}/{density}: wrong material error: {record['error']}")
                print(f"{scene}/{density} synthetic refusal: {expected}", flush=True)
        finally:
            # There may be no live process if launch or a render assertion failed.
            simctl("terminate", udid, BUNDLE, check=False, capture_output=True)
            simctl("install", udid, app)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulator", required=True, help="An explicitly selected, already booted simulator UDID")
    parser.add_argument("--app", type=Path, default=WORK / "DerivedData/Build/Products/Release-iphonesimulator" / f"{SCHEME}.app")
    args = parser.parse_args()
    try:
        udid = simulator(args.simulator)
        check_bundle(args.app)
        simctl("install", udid, args.app.resolve())
        container = Path(simctl("get_app_container", udid, BUNDLE, "data", capture_output=True, text=True).stdout.strip())
        smoke_id = uuid4().hex
        reports = WORK / "smoke" / smoke_id
        for case in CASES:
            scene, density, profile, fps, mode, expected = case
            record, preserved = launch_case(udid, container, reports, smoke_id, scene, density, profile, fps, mode)
            check_case(case, record, preserved)
            print(f"{scene}/{density} {mode}: {expected}", flush=True)
        simctl("terminate", udid, BUNDLE)
        check_negative_materials(args.app.resolve(), udid, reports, smoke_id)
        print(f"Simulator-only reports: {reports}")
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        print(f"Rust simulator smoke: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
