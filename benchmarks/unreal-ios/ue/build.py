#!/usr/bin/env python3
"""Preflight, import and cook the local Unreal iOS benchmark without deployment."""

import argparse
import hashlib
import json
import os
import plistlib
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import zipfile


PROJECT = Path(__file__).resolve().parent
PROJECT_NAME = "UnrealMobileBench"
CAPABILITIES = {
    "alpha_blend", "alpha_mask", "camera_cut", "directional_shadows", "instance_tint",
    "instancing", "lambert", "local_lights", "lod", "pbr", "sustained", "textured",
}
PROFILES = {"forward": (0, 3, 4), "deferred": (1, 0, 1)}
CANDIDATE_MINORS = (7, 8, 9)
ALIGNED_PIXEL_PROTOCOL = "ios4_1208x2624_v1"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256_stream(stream):
    digest = hashlib.sha256()
    while chunk := stream.read(1024 * 1024):
        digest.update(chunk)
    return digest.hexdigest()


def sha256(path):
    with path.open("rb") as stream:
        return sha256_stream(stream)


def safe_payload(base, name):
    require(isinstance(name, str) and re.fullmatch(r"[A-Za-z0-9_.-]+\.w3dbin", name),
            f"Unsupported payload name {name!r}")
    path = base / name
    require(path.is_file() and not path.is_symlink(), f"Missing or indirect payload {path}")
    return path


def verify_payload(kind, spec, path):
    with path.open("rb") as stream:
        header = stream.read(32)
        require(len(header) == 32, f"Truncated binary header {path}")
        magic, version, payload_kind, reserved, a, b, c, d = struct.unpack("<4s7I", header)
    require((magic, version, payload_kind, reserved) == (b"W3DB", 1, kind, 0),
            f"Invalid payload header {path}")
    if kind == 1:
        require((a, b, c, d) == (spec["vertex_count"], spec["index_count"], 48, 0)
                and a > 0 and b > 0 and b % 3 == 0 and b // 3 == spec["triangle_count"],
                f"Mesh stride/count mismatch for {path}")
        length = 32 + a * c + b * 4
    elif kind == 2:
        require((a, b, c, d) == (spec["width"], spec["height"], int(spec["srgb"]), a * b * 4),
                f"Texture dimensions/flags mismatch for {path}")
        length = 32 + d
    else:
        require((a, b, c, d) == (spec["count"], 80, 0, 0) and a > 0 and not spec["dynamic"],
                f"Only static W3DB v1 instance groups are supported ({path})")
        length = 32 + a * b
    require(path.stat().st_size == length, f"Incorrect payload byte length {path}")


def validate_manifest(path, checkpoint):
    manifest = json.loads(path.read_text())
    require(manifest["schema_version"] == "1.0.0" and re.fullmatch(r"U(?:0[1-9]|10)", manifest["scene_id"]),
            "Expected a U01–U10 v1 manifest")
    hashes = manifest["asset_hashes"]
    recorded_content = hashes["manifest_content_sha256"]
    hashes["manifest_content_sha256"] = "0" * 64
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    require(hashlib.sha256(canonical).hexdigest() == recorded_content, "Manifest content checksum mismatch")
    hashes["manifest_content_sha256"] = recorded_content
    coordinate = manifest["coordinate_system"]
    require(tuple(coordinate[k] for k in ("handedness", "up", "forward", "winding", "uv_origin", "color_space"))
            == ("right", "+Y", "-Z", "CCW", "top_left", "linear"), "Coordinate contract differs")
    extra = manifest["unreal_ios"]
    require(extra["suite"] == "w3d-unreal-ios/1", "Unrecognized benchmark suite")
    require(extra.get("camera_policy", "linear_hold_before_cut_v1") == "linear_hold_before_cut_v1",
            "Unrecognized camera replay policy")
    require(set(extra["required_features"]) <= CAPABILITIES, "Manifest requests an unsupported capability")
    selection = (manifest["scene_id"], manifest["density_label"])
    pixel_protocol = extra.get("pixel_protocol")
    aligned = pixel_protocol == ALIGNED_PIXEL_PROTOCOL
    require("pixel_protocol" not in extra or (aligned and selection in {("U03", "1x"), ("U03", "ifc_v1")}),
            "Unsupported pixel protocol for this Unreal workload")
    expected_extent = (1208, 2624) if aligned else (1206, 2622)
    config = manifest["render_config"]
    require(config["initialize_renderer"] and not config["hdr"] and not config["dynamic_resolution"]
            and not config.get("order_independent_transparency") and config["render_scale"] == 1
            and config["orientation"] == "portrait" and config["color_space"] == "srgb_target_linear_math"
            and (config["reference_width_px"], config["reference_height_px"]) == expected_extent
            and config["duration_s"] > 0 and extra["warmup_s"] > 0,
            "Render profile requires fixed native portrait SDR output")
    require(extra["msaa_by_profile"] == {"forward": 4, "deferred": 1}, "Unexpected profile MSAA")
    require(len(manifest["lighting"]["local_lights"]) == extra["local_light_count"], "Local light count mismatch")
    require(all(light["kind"] in ("point", "spot") for light in manifest["lighting"]["local_lights"]),
            "Unsupported light type")
    camera = manifest["camera_path"]
    times = [key["t"] for key in camera["keyframes"]]
    require(times and times[0] == 0 and all(left < right for left, right in zip(times, times[1:]))
            and all(cut in times[1:] for cut in extra["camera_cuts_s"]) and 0 < camera["fov_y_deg"] < 180
            and 0 < camera["near"] < camera["far"] and camera["loop_duration_s"] >= times[-1],
            "Invalid camera path/cuts")
    if checkpoint:
        require(checkpoint in {entry["id"] for entry in manifest["checkpoints"]}, "Unknown checkpoint")

    expected = manifest["asset_hashes"]["payloads"]
    checked = set()
    ids = {}
    for kind, name in ((1, "meshes"), (2, "textures"), (3, "instances")):
        ids[name] = set()
        for spec in manifest[name]:
            asset_id = spec["id"]
            require(re.fullmatch(r"[A-Za-z0-9_]+", asset_id) and asset_id.lower() not in ids[name],
                    f"Unsafe or duplicate asset id {asset_id!r}")
            ids[name].add(asset_id.lower())
            if name == "textures":
                require(spec["filter"] in ("nearest", "linear") and spec["address_mode"] in ("repeat", "clamp", "mirror"),
                        f"Unsupported sampler for {asset_id}")
            name_on_disk = spec["binary_file"]
            file = safe_payload(path.parent, name_on_disk)
            require(name_on_disk not in checked and expected.get(name_on_disk) == spec["sha256"]
                    and sha256(file) == spec["sha256"], f"Payload checksum mismatch for {file}")
            verify_payload(kind, spec, file)
            checked.add(name_on_disk)
    require(checked == set(expected), "Unreferenced payload in the manifest hash ledger")
    require(len({name.lower() for name in checked}) == len(checked), "Payload names collide on iOS")

    ids["materials"] = set()
    for material in manifest["materials"]:
        asset_id = material["id"]
        require(re.fullmatch(r"[A-Za-z0-9_]+", asset_id) and asset_id.lower() not in ids["materials"],
                f"Unsafe or duplicate material id {asset_id!r}")
        ids["materials"].add(asset_id.lower())
        texture = material.get("texture_id")
        model = material["shader_model"]
        blend = material["blend"]
        require(model in ("unlit", "lambert", "pbr") and blend in ("opaque", "mask", "alpha")
                and material["cull"] in ("none", "back") and material["depth_test"]
                and material["depth_write"] == (blend != "alpha")
                and (texture is None or texture.lower() in ids["textures"]), f"Unsupported material {asset_id}")
        require(blend != "mask" or 0 <= material["alpha_cutoff"] <= 1, f"Invalid mask cut-off for {asset_id}")
        require(model != "pbr" or (0 <= material["metallic"] <= 1 and 0 <= material["roughness"] <= 1),
                f"Invalid PBR factor for {asset_id}")
    lods = {item["id"] for item in manifest["lod_config"]}
    for lod in manifest["lod_config"]:
        levels = lod["levels"]
        require(all(level["mesh_id"].lower() in ids["meshes"] for level in levels)
                and sorted({level["distance"] for level in levels}) == [level["distance"] for level in levels],
                f"Invalid LOD references for {lod['id']}")
    for node in manifest["nodes"]:
        group = node.get("instance_group_id")
        lod = node.get("lod_group_id")
        require(len(node["transform_cols"]) == 16 and node["mesh_id"].lower() in ids["meshes"]
                and node["material_id"].lower() in ids["materials"]
                and (group is None or group.lower() in ids["instances"])
                and (lod is None or (group is not None and lod in lods)), f"Invalid node {node['id']}")

    if aligned or selection == ("U03", "ifc_v1"):
        require(path.name == "manifest.json" and path.parent.name == selection[1]
                and path.parent.parent.name == selection[0], "Expected the indexed Unreal workload path")
        suite_dir = str(PROJECT.parent)
        sys.path.insert(0, suite_dir)
        try:
            import scenes
            entry, _ = scenes.validate(path.parents[2], selection)
        finally:
            sys.path.remove(suite_dir)
        require(sha256(path) == entry["manifest_sha256"], "Indexed Unreal manifest SHA-256 mismatch")

    return manifest


def change_ini(text, key, value):
    changed, count = re.subn(rf"^{re.escape(key)}=.*$", f"{key}={value}", text, flags=re.MULTILINE)
    require(count == 1, f"Expected one configuration key {key}")
    return changed


def stage_project(args, manifest):
    manifest_path, profile, fps = args.manifest, args.profile, args.fps
    checkpoint, output = args.checkpoint, args.output
    require(not output.exists(), f"Output already exists: {output}")
    require(not output.is_relative_to(PROJECT), "Choose an output directory outside the source project")
    output.mkdir(parents=True)
    staged = output / "project"
    for part in ("Config", "Source"):
        shutil.copytree(PROJECT / part, staged / part)
    shutil.copy2(PROJECT / "UnrealMobileBench.uproject", staged)
    content = staged / "Content" / "BenchInput"
    content.mkdir(parents=True)
    shutil.copy2(manifest_path, content / "manifest.json")
    import_content = output / "import-input"
    import_content.mkdir()
    shutil.copy2(manifest_path, import_content / "manifest.json")
    for name in manifest["asset_hashes"]["payloads"]:
        shutil.copy2(manifest_path.parent / name, import_content / name)
    for item in manifest["instances"]:
        shutil.copy2(import_content / item["binary_file"], content / item["binary_file"])
    for name, digest in manifest["asset_hashes"]["payloads"].items():
        require(sha256(import_content / name) == digest, "Input changed during staging")

    config = staged / "Config" / "DefaultEngine.ini"
    text = config.read_text()
    shading, aa, samples = PROFILES[profile]
    expected_bundle = f"{args.bundle_prefix}.{profile}.fps{fps}"
    settings = {
        "r.Mobile.ShadingPath": shading,
        "r.Mobile.AntiAliasing": aa,
        "r.MobileMSAA": samples,
        "r.MSAACount": samples,
        "FrameRateLock": f"PUFRL_{fps}",
        "BundleIdentifier": expected_bundle,
        "r.Forward.MaxCulledLightsPerCell": max(32, manifest["unreal_ios"]["local_light_count"]),
    }
    for key, value in settings.items():
        text = change_ini(text, key, value)
    text += (
        "\n[/Script/MacTargetPlatform.XcodeProjectSettings]\n"
        "bUseModernXcode=True\n"
        "bUseAutomaticCodeSigning=False\n"
        f"BundleIdentifier={expected_bundle}\n"
    )
    if args.team:
        text += f"CodeSigningTeam={args.team}\n"
    unused_shader_workers = max(0, (os.cpu_count() or 1) - 4)
    text += (
        "\n[DevOptions.Shaders]\n"
        f"NumUnusedShaderCompilingThreads={unused_shader_workers}\n"
        f"NumUnusedShaderCompilingThreadsDuringGame={unused_shader_workers}\n"
    )
    config.write_text(text)

    run = {
        "schema": "unreal-ios-packaged-run/1",
        "profile": profile,
        "fps": fps,
        "checkpoint": checkpoint,
        "scene": manifest["scene_id"],
        "density": manifest["density_label"],
        "bundle_id": expected_bundle,
        "manifest_sha256": sha256(content / "manifest.json"),
        "manifest_content_sha256": manifest["asset_hashes"]["manifest_content_sha256"],
        "source_payloads_sha256": manifest["asset_hashes"]["payloads"],
        "config_sha256": sha256(config),
        "target": "iOS arm64 Shipping",
        "adapter_sources_sha256": {
            str(path.relative_to(PROJECT)): sha256(path)
            for parent in ("Source", "Config")
            for path in sorted((PROJECT / parent).rglob("*")) if path.is_file()
        },
        "status": "prepared",
    }
    if "pixel_protocol" in manifest["unreal_ios"]:
        run["pixel_protocol"] = manifest["unreal_ios"]["pixel_protocol"]
    require(run["manifest_sha256"] == sha256(import_content / "manifest.json"), "Manifest changed during staging")
    for file_name in ("build.py", "UnrealMobileBench.uproject"):
        run["adapter_sources_sha256"][file_name] = sha256(PROJECT / file_name)
    (content / "run.json").write_text(json.dumps(run, indent=2, sort_keys=True) + "\n")
    (output / "build.json").write_text(json.dumps(run, indent=2, sort_keys=True) + "\n")
    return staged, import_content / "manifest.json", run


def command_output(*args):
    return subprocess.run(args, check=True, text=True, capture_output=True).stdout.strip()


def preflight(engine):
    require(sys.platform == "darwin", "Building the iOS target requires a supported Mac")
    require(engine and engine.is_dir(), "Provide --engine /path/to/installed-Unreal")
    version = json.loads((engine / "Engine/Build/Build.version").read_text())
    require(version["MajorVersion"] == 5 and version["MinorVersion"] in CANDIDATE_MINORS,
            "Expected an installed UE 5.7, 5.8, or 5.9 candidate")
    editor = engine / "Engine/Binaries/Mac/UnrealEditor.app/Contents/MacOS/UnrealEditor"
    build = engine / "Engine/Build/BatchFiles/Mac/Build.sh"
    uat = engine / "Engine/Build/BatchFiles/RunUAT.sh"
    require(all(path.is_file() for path in (editor, build, uat)), "Installed UE Mac editor/build tools are incomplete")
    sdk = command_output("xcrun", "--sdk", "iphoneos", "--show-sdk-version")
    command_output("xcrun", "--sdk", "iphoneos", "--find", "metal")
    return editor, build, uat, {"unreal_build_version": version, "iphoneos_sdk": sdk,
        "xcode_version": command_output("xcodebuild", "-version")}


def logged(log_dir, name, args):
    print(f"Running {name}; log {log_dir / name}.log", flush=True)
    with (log_dir / (name + ".log")).open("w") as log:
        log.write(json.dumps([str(arg) for arg in args]) + "\n")
        log.flush()
        subprocess.run(args, stdout=log, stderr=subprocess.STDOUT, check=True)


def nonempty_digest(path):
    require(path.is_file() and path.stat().st_size > 0, f"Missing or empty cooked input: {path}")
    return sha256(path)


def inspect_cook(staged):
    receipt_path = staged / "Binaries" / "IOS" / f"{PROJECT_NAME}-IOS-Shipping.target"
    receipt = json.loads(receipt_path.read_text())
    require((receipt["TargetName"], receipt["Platform"], receipt["Configuration"])
            == (PROJECT_NAME, "IOS", "Shipping"), "Target receipt is not for the iOS Shipping project")
    cooked = staged / "Saved" / "Cooked" / "IOS"
    content = cooked / PROJECT_NAME / "Content"
    generated = content / "BenchGenerated"
    manifest = json.loads((staged / "Content" / "BenchInput" / "manifest.json").read_text())
    materials = {f"M_{spec['id']}" for spec in manifest["materials"]}
    materials.update(f"MI_{node['material_id']}" for node in manifest["nodes"] if node.get("instance_group_id"))
    assets = materials | {f"T_{spec['id']}" for spec in manifest["textures"]} | {
        f"SM_{spec['id']}" for spec in manifest["meshes"]
    }
    map_path = generated / "BenchMain.umap"
    files = [map_path, map_path.with_suffix(".uexp")]
    files.extend(generated / f"{asset}{ext}" for asset in sorted(assets) for ext in (".uasset", ".uexp"))
    cooked_assets = {path.relative_to(cooked).as_posix(): nonempty_digest(path) for path in files}

    shader_format = "SF_METAL_ES3_1_IOS-METAL_ES3_1_IOS"
    shaders = {}
    asset_info = {}
    for role in ("Global", PROJECT_NAME):
        archive = content / f"ShaderArchive-{role}-{shader_format}.ushaderbytecode"
        info = content / f"ShaderAssetInfo-{role}-{shader_format}.assetinfo.json"
        native_name = re.compile(
            rf"{re.escape(role)}_SF_METAL_ES3_1_IOS(?:-METAL_ES3_1_IOS)?(?:\.\d+)?\.metallib",
            re.IGNORECASE,
        )
        libraries = sorted(path for path in content.glob("*.metallib") if native_name.fullmatch(path.name))
        if archive.is_file():
            libraries.append(archive)
        require(libraries, f"Missing the cooked {role} Metal ES3.1 shader library")
        shaders.update((path.relative_to(cooked).as_posix(), nonempty_digest(path)) for path in libraries)
        if archive.is_file() or info.is_file():
            asset_info[info.relative_to(cooked).as_posix()] = nonempty_digest(info)
            if role == PROJECT_NAME:
                info_data = json.loads(info.read_text())
                linked = {asset for entry in info_data["ShaderCodeToAssets"] for asset in entry["Assets"]}
                missing = {f"/Game/BenchGenerated/{asset}" for asset in materials} - linked
                require(not missing, f"Cooked Metal shader library is missing material links: {sorted(missing)}")

    evidence = {
        "cooked_map_sha256": cooked_assets[map_path.relative_to(cooked).as_posix()],
        "cooked_asset_sha256": cooked_assets,
        "cooked_mobile_metal_shader_libraries": shaders,
        "cooked_mobile_metal_shader_asset_info": asset_info,
        "ios_shipping_receipt_sha256": nonempty_digest(receipt_path),
    }
    if (manifest.get("scene_id"), manifest.get("density_label")) == ("U03", "ifc_v1"):
        import_receipt = staged / "Saved" / "BenchIfcImport.json"
        imported = json.loads(import_receipt.read_text())
        expected = {
            mesh["id"]: {"triangles": mesh["triangle_count"], "indices": mesh["index_count"],
                         "render_vertices": mesh["vertex_count"]}
            for mesh in manifest["meshes"]
        }
        require(imported == expected, "IFC editor import receipt differs from the expected per-mesh counts")
        evidence["ifc_imported_meshes"] = imported
        evidence["ifc_import_receipt_sha256"] = nonempty_digest(import_receipt)
    return evidence


def inspect_app(app, staged, run, log_dir):
    info = plistlib.loads((app / "Info.plist").read_bytes())
    require(info.get("CFBundleIdentifier") == run["bundle_id"], "App bundle ID differs from the requested profile")
    require(info.get("CFBundleSupportedPlatforms") == ["iPhoneOS"], "App is not targeted at physical iOS")
    executable = info["CFBundleExecutable"]
    require(re.fullmatch(r"[A-Za-z0-9_-]+", executable), "Invalid app executable name")
    require(command_output("xcrun", "lipo", "-archs", app / executable) == "arm64",
            "App executable is not arm64")
    logged(log_dir, "macho", ["xcrun", "vtool", "-show-build", app / executable])
    require(re.search(r"^\s*platform\s+IOS\s*$", (log_dir / "macho.log").read_text(), re.MULTILINE),
            "Executable Mach-O build platform is not iOS")

    # The iOS platform remaps staged NonUFS files to lowercase under cookeddata.
    packaged_input = Path("cookeddata") / PROJECT_NAME.lower() / "content" / "benchinput"
    source = staged / "Content" / "BenchInput"
    input_files = {
        (packaged_input / path.name.lower()).as_posix(): sha256(path)
        for path in sorted(source.iterdir()) if path.is_file()
    }
    for name, digest in input_files.items():
        require(sha256(app / name) == digest, f"Staged benchmark input differs: {name}")
    containers = sorted(path for path in app.rglob("*.pak") if path.parent.name.casefold() == "paks")
    require(containers, "App is missing the staged Unreal content container")
    return executable, {
        "app_minimum_os_version": info["MinimumOSVersion"],
        "executable_sha256": sha256(app / executable),
        "packaged_bench_input_sha256": input_files,
        "pak_files": [str(path.relative_to(app)) for path in containers],
    }


def verify_ipa(package, app, executable, run, input_files):
    prefix = f"Payload/{app.name}/"
    with zipfile.ZipFile(package) as ipa:
        names = ipa.namelist()
        require(names.count(prefix + "Info.plist") == 1, "Could not identify the app in the IPA")
        info = plistlib.loads(ipa.read(prefix + "Info.plist"))
        require(info.get("CFBundleIdentifier") == run["bundle_id"], "IPA bundle ID differs from the requested profile")
        require(info.get("CFBundleExecutable") == executable, "IPA executable differs from the app bundle")
        require(prefix + "_CodeSignature/CodeResources" in names and prefix + "embedded.mobileprovision" in names,
                "IPA is missing its local signature or provisioning profile")
        for path, digest in {executable: sha256(app / executable), **input_files}.items():
            relative = prefix + path
            require(names.count(relative) == 1, f"IPA is missing or duplicates {path}")
            with ipa.open(relative) as stream:
                require(sha256_stream(stream) == digest, f"IPA entry differs from the verified app: {path}")
        require(ipa.testzip() is None, "IPA contains a corrupt ZIP entry")


def package(args, staged, input_manifest, run, tools):
    editor, build, uat, versions = tools
    run.update(versions)
    project = staged / "UnrealMobileBench.uproject"
    version = versions["unreal_build_version"]
    descriptor = json.loads(project.read_text())
    descriptor["EngineAssociation"] = f"{version['MajorVersion']}.{version['MinorVersion']}"
    project.write_text(json.dumps(descriptor, indent=2) + "\n")
    run["packaged_project_descriptor_sha256"] = sha256(project)
    run_json = json.dumps(run, indent=2, sort_keys=True) + "\n"
    (staged / "Content" / "BenchInput" / "run.json").write_text(run_json)
    (args.output / "build.json").write_text(run_json)
    log_dir = args.output / "logs"
    log_dir.mkdir()
    generated = staged / "Content" / "BenchGenerated"
    generated.mkdir()
    logged(log_dir, "build-editor", [build, "UnrealMobileBenchEditor", "Mac", "Development",
        f"-Project={project}", "-WaitMutex", "-NoUBA", "-MaxParallelActions=4"])
    # This is the UnrealEditor executable run in unattended commandlet mode.
    # The entire value is a single argv element, including paths with spaces.
    logged(log_dir, "import", [editor, project, "-run=BenchImport", f'-Manifest="{input_manifest}"',
        "-unattended", "-nop4", "-nosplash", "-nullrhi", "-NoSound", "-NoAnalytics",
        "-ddc=NoShared", "-stdout", "-FullStdOutLogOutput"])
    require((generated / "BenchMain.umap").is_file(), "Import did not save the benchmark map")
    archive = args.output / "archive"
    signing_options = (
        f"CODE_SIGN_STYLE=Automatic DEVELOPMENT_TEAM={args.team}" if args.team else "CODE_SIGNING_ALLOWED=NO")
    # UBT would otherwise finalize an uncooked Xcode app without the arguments
    # supplied to AutomationTool's later, local-only Stage and Package builds.
    logged(log_dir, "shipping", ["env", "UE_BUILD_FROM_XCODE=1", "UBT_NO_POST_DEPLOY=true",
        uat, "-WaitForUATMutex", "BuildCookRun", f"-project={project}", "-platform=IOS", "-clientconfig=Shipping",
        "-build", "-skipbuildeditor", "-cook", "-stage", "-pak", "-package", "-archive",
        f"-archivedirectory={archive}", "-unattended", "-nop4", "-utf8output", "-ddc=NoShared",
        "-AdditionalCookerOptions=-NoAnalytics", "-UbtArgs=-WaitMutex -NoUBA -MaxParallelActions=4",
        f"-XcodeBuildOptions=-hideShellScriptEnvironment {signing_options}"])
    finished = finalize_app(archive, staged, run, log_dir, args.team)
    (args.output / "build.json").write_text(json.dumps(finished, indent=2, sort_keys=True) + "\n")


def finalize_app(archive, staged, run, log_dir, team):
    apps = sorted(app for app in archive.rglob("*.app") if not any(p.suffix == ".app" for p in app.parents))
    require(len(apps) == 1, "Expected exactly one archived Shipping .app")
    app = apps[0]
    require(sha256(staged / "Config" / "DefaultEngine.ini") == run["config_sha256"],
            "Generated engine settings changed during the build")
    executable, app_evidence = inspect_app(app, staged, run, log_dir)
    run.update(inspect_cook(staged))
    run.update(app_evidence)
    if team:
        logged(log_dir, "signature", ["codesign", "--verify", "--deep", "--strict", app])
        logged(log_dir, "signing-team", ["codesign", "--display", "--verbose=4", app])
        require(f"TeamIdentifier={team}" in (log_dir / "signing-team.log").read_text().splitlines(),
                "Signed app team does not match the requested Apple development team")
        payload = archive / "Payload"
        payload.mkdir(exist_ok=True)
        if app.parent != payload:
            app.rename(payload / app.name)
            app = payload / app.name
        package_path = archive / f"{PROJECT_NAME}-IOS-Shipping.ipa"
        with TemporaryDirectory(dir=archive) as temp_dir:
            candidate = Path(temp_dir) / package_path.name
            logged(log_dir, "ipa", ["ditto", "-c", "-k", "--norsrc", "--keepParent", payload, candidate])
            verify_ipa(candidate, app, executable, run, app_evidence["packaged_bench_input_sha256"])
            candidate.replace(package_path)
        run.update(status="packaged", ipa=str(package_path), ipa_sha256=sha256(package_path),
                   signing_team=team)
    else:
        run.update(status="packaged_unsigned")
    run["app"] = str(app)
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("verify", "prepare", "build"))
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--profile", required=True, choices=PROFILES)
    parser.add_argument("--fps", required=True, type=int, choices=(30, 60))
    parser.add_argument("--checkpoint", default="", help="Create a capture-only run for this checkpoint ID")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--engine", type=Path)
    parser.add_argument("--bundle-prefix", default="org.wgpu3d.mobilebench")
    parser.add_argument("--team", help="Existing Apple signing team ID for modern Xcode signing")
    args = parser.parse_args()
    try:
        args.manifest = args.manifest.resolve(strict=True)
        require(re.fullmatch(r"(?:[a-zA-Z0-9-]+\.)+[a-zA-Z0-9-]+", args.bundle_prefix), "Invalid bundle prefix")
        require(not args.team or re.fullmatch(r"[A-Z0-9]{10}", args.team), "Invalid Apple signing team ID")
        manifest = validate_manifest(args.manifest, args.checkpoint)
        if args.action == "verify":
            print(f"Verified {manifest['scene_id']}/{manifest['density_label']} ({args.profile}, {args.fps} fps)")
            return 0
        require(args.output is not None, "Specify a new --output directory")
        args.output = args.output.resolve()
        tools = preflight(args.engine.resolve() if args.engine else None) if args.action == "build" else None
        staged, input_manifest, run = stage_project(args, manifest)
        if tools:
            package(args, staged, input_manifest, run, tools)
        print(args.output / "build.json")
        return 0
    except (OSError, ValueError, KeyError, TypeError, plistlib.InvalidFileException,
            subprocess.CalledProcessError, zipfile.BadZipFile) as error:
        print(f"Unreal iOS benchmark: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
