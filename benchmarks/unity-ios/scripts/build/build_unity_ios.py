"""Build and export the Unity 6.7 LTS (6000.7.0f1) URP iOS reference apps (`UnityBenchShell` and `UnityBench`)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import plistlib
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPTS_DIR / "environment") not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR / "environment"))
if str(SCRIPTS_DIR / "build") not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR / "build"))
if str(SCRIPTS_DIR / "analysis") not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR / "analysis"))

# app_fingerprint: the identity of one built app (also used for the Rust apps); re-exported here.
from build_rust_ios import app_fingerprint, discover_available_device_udid, discover_team_id  # noqa: E402,F401
from doctor import discover_unity  # noqa: E402
import unity_variants  # noqa: E402

BENCH_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = BENCH_ROOT.parents[1]
UNITY_DIR = BENCH_ROOT / "unity"
OUT_ROOT = REPO_ROOT / "out" / "unity-ios-phase0"
BUILDS_DIR = OUT_ROOT / "builds"
MANIFESTS_DIR = OUT_ROOT / "manifests"
UNITY_XCODE_OUT = BUILDS_DIR / "unity-xcode"
UNITY_SHELL_XCODE_OUT = BUILDS_DIR / "unity-xcode-shell"

UNITY_BUNDLE_ID = unity_variants.bundle_id(unity_variants.FORWARD)
UNITY_SHELL_BUNDLE_ID = "com.wgpu3d.bench.phase0.unity.shell"
SUMMARY_PATH = BUILDS_DIR / "unity-build-summary.json"

# The Unity editor method that exports each renderer variant's benchmark app.
EXPORT_METHODS = {
    unity_variants.FORWARD: "WGPU3DBench.Editor.BenchmarkBuild.BuildBenchmarkIOS",
    unity_variants.FORWARD_PLUS: "WGPU3DBench.Editor.BenchmarkBuild.BuildForwardPlusVariant",
}
# Tracked files a non-default variant's export changes on purpose and the build puts back
# afterwards (byte for byte, once the editor has quit): the renderer mode of the renderer asset,
# the shader prefiltering keys URP writes into the pipeline asset for the variant it built, and
# the settings Unity saves when it quits. A change to any other tracked file still fails the build.
VARIANT_RESTORED_FILES = (
    "benchmarks/unity-ios/unity/Assets/Settings/URP-Forward-Pipeline.asset",
    "benchmarks/unity-ios/unity/Assets/Settings/URP-Forward-Renderer.asset",
    "benchmarks/unity-ios/unity/ProjectSettings/ProjectSettings.asset",
    "benchmarks/unity-ios/unity/ProjectSettings/GraphicsSettings.asset",
)


def variant_dirs(variant: str) -> tuple[Path, Path]:
    """The Xcode export and DerivedData directories of a renderer variant's benchmark app."""
    xcode, derived = unity_variants.VARIANT_DIRS[variant]
    return BUILDS_DIR / xcode, BUILDS_DIR / derived


def snapshot_files(rels: tuple[str, ...], repo: Path = REPO_ROOT) -> dict[str, bytes | None]:
    """The bytes of each file (repository-relative), None for a missing one."""
    return {rel: ((repo / rel).read_bytes() if (repo / rel).is_file() else None) for rel in rels}


def restore_files(snapshot: dict[str, bytes | None], repo: Path = REPO_ROOT) -> list[str]:
    """Put back the snapshotted files whose bytes changed; returns which were restored."""
    restored: list[str] = []
    for rel, data in sorted(snapshot.items()):
        path = repo / rel
        now = path.read_bytes() if path.is_file() else None
        if now == data:
            continue
        if data is None:
            path.unlink()
        else:
            path.write_bytes(data)
        restored.append(rel)
    return restored


def merge_builds(previous: dict[str, Any] | None, new_builds: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The summary's app list after a build: the new entries, plus the previous summary's entries
    of other (name, renderer variant) pairs, so that building the Forward+ app keeps the Forward
    apps (and the other way round). An entry without a variant is a Forward build (older summaries)."""
    def key(b: dict[str, Any]) -> tuple[str, str]:
        return (str(b.get("name")), str(b.get("renderer_variant") or unity_variants.FORWARD))

    replaced = {key(b) for b in new_builds}
    # Kept entries say their variant (an older one's is Forward), so that no reader falls back to
    # the summary's frozen_config, which describes the latest build only.
    kept = [
        {**b, "renderer_variant": unity_variants.entry_variant(b)}
        for b in (previous or {}).get("builds") or []
        if isinstance(b, dict) and key(b) not in replaced
    ]
    return sorted(kept + new_builds, key=key)


def stage_unity_assets(include_assets: bool = True) -> None:
    dest = UNITY_DIR / "Assets" / "StreamingAssets" / "Generated"
    meta = UNITY_DIR / "Assets" / "StreamingAssets" / "Generated.meta"
    if dest.exists():
        shutil.rmtree(dest)
    if meta.is_file():
        meta.unlink()
    if include_assets:
        if not (MANIFESTS_DIR / "index.json").is_file():
            raise RuntimeError(f"Generated manifests missing in {MANIFESTS_DIR}. Run `benchmark generate-scenes` first.")
        shutil.copytree(MANIFESTS_DIR, dest)


def tracked_file_hashes(root: Path = UNITY_DIR, repo: Path = REPO_ROOT) -> dict[str, str]:
    """SHA-256 of every git-tracked file under `root` (paths relative to the repository). The
    Unity export must leave these as they were (`changed_tracked_files`)."""
    proc = subprocess.run(["git", "ls-files", "-z", "--", str(root)], cwd=repo, capture_output=True, check=False)
    if proc.returncode != 0:
        return {}
    out: dict[str, str] = {}
    for rel in filter(None, proc.stdout.decode("utf-8").split("\0")):
        path = repo / rel
        if path.is_file():
            out[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
        else:
            out[rel] = "missing"
    return out


def changed_tracked_files(before: dict[str, str], after: dict[str, str]) -> list[str]:
    """Tracked files whose content the export changed (or removed)."""
    return sorted(k for k in before.keys() | after.keys() if before.get(k) != after.get(k))


def app_bundle_identifier(app_path: Path) -> str | None:
    """CFBundleIdentifier of a built .app (None without a readable Info.plist)."""
    try:
        with (app_path / "Info.plist").open("rb") as fh:
            value = plistlib.load(fh).get("CFBundleIdentifier")
    except (OSError, ValueError, plistlib.InvalidFileException):
        return None
    return str(value) if value else None


def _write_summary(payload: dict[str, Any]) -> None:
    out_path = SUMMARY_PATH
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


def _run_unity_export(
    editor_path: str, method: str, xcode_out: Path, log_path: Path, prepare_only: bool = False, bundle_id: str | None = None
) -> int:
    if not prepare_only:
        xcode_out.mkdir(parents=True, exist_ok=True)
    cmd = [
        editor_path,
        "-batchmode",
        "-nographics",
        "-quit",
        "-projectPath",
        str(UNITY_DIR),
    ]
    if not prepare_only:
        cmd.extend(["-buildTarget", "iOS"])
    cmd.extend(["-executeMethod", method, "-logFile", str(log_path)])
    env = dict(os.environ, BENCH_UNITY_XCODE_OUT=str(xcode_out))
    if bundle_id:
        # The benchmark app's bundle id comes from the suite spec (BenchmarkBuild.BenchBundleId).
        env["BENCH_UNITY_BUNDLE_ID"] = bundle_id
    proc = subprocess.run(cmd, env=env, check=False)
    return proc.returncode


def _patch_unity_info_plist(xcode_dir: Path) -> None:
    info_plist = xcode_dir / "Info.plist"
    if not info_plist.is_file():
        return
    with info_plist.open("rb") as fh:
        plist = plistlib.load(fh)
    plist["CADisableMinimumFrameDurationOnPhone"] = True
    plist["CADisableMinimumFrameDuration"] = True
    plist["UIStatusBarHidden"] = True
    plist["UIViewControllerBasedStatusBarAppearance"] = False
    with info_plist.open("wb") as fh:
        plistlib.dump(plist, fh)


def _build_and_archive_unity_xcode(
    name: str,
    bundle_id: str,
    xcode_dir: Path,
    derived_dir: Path,
    team_id: str | None,
    device_udid: str | None,
    archive: bool = True,
    renderer_variant: str | None = None,
    allow_provisioning_updates: bool = False,
) -> dict[str, Any]:
    # Archives and exports of a non-default variant get their own directories.
    artifact = name if renderer_variant in (None, unity_variants.FORWARD) else f"{name}-{renderer_variant}"
    proj = xcode_dir / "Unity-iPhone.xcodeproj"
    if not proj.exists():
        raise FileNotFoundError(f"Exported Unity Xcode project not found: {proj}")
    _patch_unity_info_plist(xcode_dir)
    derived_dir.mkdir(parents=True, exist_ok=True)
    dest = f"platform=iOS,id={device_udid}" if device_udid else "generic/platform=iOS"
    common = [
        "xcodebuild",
        "-project",
        str(proj),
        "-scheme",
        "Unity-iPhone",
        "-configuration",
        "Release",
        "-destination",
        dest,
        "-derivedDataPath",
        str(derived_dir),
    ]
    if team_id:
        common.extend([f"DEVELOPMENT_TEAM={team_id}", "CODE_SIGN_STYLE=Automatic"])
        if allow_provisioning_updates:
            common.append("-allowProvisioningUpdates")
    else:
        common.append("CODE_SIGNING_ALLOWED=NO")

    subprocess.run(common + ["build"], cwd=xcode_dir, check=True)
    products_dir = derived_dir / "Build" / "Products" / "Release-iphoneos"
    apps = sorted(products_dir.glob("*.app"))
    app_path = apps[0] if apps else (products_dir / "Unity-iPhone.app")
    built_id = app_bundle_identifier(app_path)
    if built_id is not None and built_id != bundle_id:
        # Two variants under one bundle id would replace each other on the phone, and the runs of
        # one would be labelled as the other.
        raise RuntimeError(f"{name} ({renderer_variant or unity_variants.FORWARD}) was built as {built_id}, not {bundle_id} (suite spec unity_renderer)")

    info: dict[str, Any] = {
        "name": name,
        "bundle_id": bundle_id,
        "renderer_variant": renderer_variant,
        "built_utc": datetime.now(timezone.utc).isoformat(),
        "configuration": "Release",
        "xcode_dir": str(xcode_dir),
        "derived_dir": str(derived_dir),
        "app_path": str(app_path),
        "app_exists": app_path.exists(),
        "app_fingerprint": app_fingerprint(app_path),
    }

    if archive and team_id:
        archive_path = BUILDS_DIR / "archives" / f"{artifact}.xcarchive"
        archive_path.parent.mkdir(parents=True, exist_ok=True)
        if archive_path.exists():
            shutil.rmtree(archive_path)
        subprocess.run(
            [
                "xcodebuild",
                "-project",
                str(proj),
                "-scheme",
                "Unity-iPhone",
                "-configuration",
                "Release",
                "-destination",
                "generic/platform=iOS",
                "-derivedDataPath",
                str(derived_dir),
                "-archivePath",
                str(archive_path),
                f"DEVELOPMENT_TEAM={team_id}",
                "CODE_SIGN_STYLE=Automatic",
                *(["-allowProvisioningUpdates"] if allow_provisioning_updates else []),
                "archive",
            ],
            cwd=xcode_dir,
            check=True,
        )
        info["archive_path"] = str(archive_path)

        export_dir = BUILDS_DIR / "exports" / artifact
        if export_dir.exists():
            shutil.rmtree(export_dir)
        export_dir.mkdir(parents=True, exist_ok=True)
        opts_plist = export_dir / "ExportOptions.plist"
        auto_opts = {
            "method": "debugging",
            "signingStyle": "automatic",
            "teamID": team_id,
            "thinning": "<thin-for-all-variants>",
            "compileBitcode": False,
        }
        with opts_plist.open("wb") as fh:
            plistlib.dump(auto_opts, fh)
        exp_proc = subprocess.run(
            [
                "xcodebuild",
                "-exportArchive",
                "-archivePath",
                str(archive_path),
                "-exportPath",
                str(export_dir),
                "-exportOptionsPlist",
                str(opts_plist),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if exp_proc.returncode != 0:
            manual_opts = {
                "method": "debugging",
                "signingStyle": "manual",
                "teamID": team_id,
                "provisioningProfiles": {bundle_id: "iOS Team Provisioning Profile: *"},
                "thinning": "<thin-for-all-variants>",
                "compileBitcode": False,
            }
            with opts_plist.open("wb") as fh:
                plistlib.dump(manual_opts, fh)
            exp_proc = subprocess.run(
                [
                    "xcodebuild",
                    "-exportArchive",
                    "-archivePath",
                    str(archive_path),
                    "-exportPath",
                    str(export_dir),
                    "-exportOptionsPlist",
                    str(opts_plist),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
        thinning_report = export_dir / "App Thinning Size Report.txt"
        info["export_exit_code"] = exp_proc.returncode
        info["thinning_report_path"] = str(thinning_report) if thinning_report.is_file() else None
        if exp_proc.returncode != 0:
            info["export_error"] = (exp_proc.stdout + "\n" + exp_proc.stderr)[-1200:]
    return info


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Unity 6.7 LTS iOS reference apps.")
    parser.add_argument(
        "--renderer-variant",
        choices=unity_variants.variants(),
        default=unity_variants.FORWARD,
        help="forward: the shell and the Forward benchmark app; forward_plus: the Forward+ benchmark app only (its own bundle id and directories; the other apps in the summary are kept)",
    )
    parser.add_argument("--allow-any-unity-version", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--skip-unity-export", action="store_true")
    parser.add_argument("--no-archive", action="store_true")
    parser.add_argument("--allow-provisioning-updates", action="store_true", help="Pass -allowProvisioningUpdates to xcodebuild")
    args = parser.parse_args()
    variant = args.renderer_variant
    default_variant = variant == unity_variants.FORWARD
    bench_xcode, bench_derived = variant_dirs(variant)

    unity = discover_unity()
    if not unity["installed_editors"]:
        _write_summary(
            {
                "status": "BLOCKED",
                "reason": "Unity Hub / Unity 6000.7.0f1 is not installed on this host.",
                "required_version": "6000.7.0f1",
                "required_modules": ["iOS Build Support", "IL2CPP"],
                "project_path": str(UNITY_DIR),
            }
        )
        return 3

    preferred = next((u for u in unity["installed_editors"] if u["version"] == "6000.7.0f1"), None)
    selected = preferred or (unity["installed_editors"][0] if args.allow_any_unity_version else None)
    if selected is None:
        _write_summary(
            {
                "status": "BLOCKED",
                "reason": "Required Unity 6000.7.0f1 not found. Pass --allow-any-unity-version to label another version separately.",
                "installed_editors": unity["installed_editors"],
                "project_path": str(UNITY_DIR),
            }
        )
        return 3

    if not args.prepare_only and not args.skip_unity_export and (not selected["ios_build_support"] or not selected["il2cpp_support"]):
        missing = []
        if not selected["ios_build_support"]:
            missing.append("iOS Build Support (PlaybackEngines/iOSSupport)")
        if not selected["il2cpp_support"]:
            missing.append("IL2CPP")
        _write_summary(
            {
                "status": "BLOCKED",
                "reason": f"Unity {selected['version']} is installed at {selected['path']}, but missing: {', '.join(missing)}.",
                "editor": selected,
                "required_modules": ["iOS Build Support", "IL2CPP"],
                "project_path": str(UNITY_DIR),
            }
        )
        return 3

    BUILDS_DIR.mkdir(parents=True, exist_ok=True)
    if args.prepare_only:
        stage_unity_assets(include_assets=True)
        log_path = BUILDS_DIR / "unity-prepare.log"
        rc = _run_unity_export(selected["path"], "WGPU3DBench.Editor.BenchmarkBuild.PrepareProjectAssets", UNITY_XCODE_OUT, log_path, prepare_only=True)
        _write_summary({"status": "PASS" if rc == 0 else "FAIL", "mode": "prepare_only", "returncode": rc, "editor": selected, "log_path": str(log_path)})
        return rc

    restored: list[str] = []
    previous = _load_summary()
    if not args.skip_unity_export:
        # The export must not modify tracked files (it used to re-save both scenes with new
        # fileIDs): checked across both exports, which fail the build if it does.
        tracked_before = tracked_file_hashes()
        if default_variant:
            # 1. Export S00 minimal shell without StreamingAssets/Generated (renderer-independent;
            # built with the default variant only).
            stage_unity_assets(include_assets=False)
            rc_shell = _run_unity_export(selected["path"], "WGPU3DBench.Editor.BenchmarkBuild.BuildShellS00", UNITY_SHELL_XCODE_OUT, BUILDS_DIR / "unity-shell-export.log")
            if rc_shell != 0:
                _write_summary({"status": "FAIL", "stage": "unity_shell_export", "returncode": rc_shell, "log_path": str(BUILDS_DIR / "unity-shell-export.log")})
                return rc_shell

        # 2. Export full benchmark app with all StreamingAssets/Generated
        stage_unity_assets(include_assets=True)
        log_name = "unity-batch-export.log" if default_variant else f"unity-batch-export-{variant}.log"
        snapshot = snapshot_files(VARIANT_RESTORED_FILES) if not default_variant else {}
        try:
            rc_full = _run_unity_export(
                selected["path"], EXPORT_METHODS[variant], bench_xcode, BUILDS_DIR / log_name, bundle_id=unity_variants.bundle_id(variant)
            )
        finally:
            # The editor has quit: put back what the variant's export changed on purpose.
            restored = restore_files(snapshot)
        if rc_full != 0:
            _write_summary({"status": "FAIL", "stage": "unity_bench_export", "returncode": rc_full, "log_path": str(BUILDS_DIR / log_name)})
            return rc_full
        # The bench lit shader must keep the variant that runs this renderer's light loop
        # (Forward+: _CLUSTER_LIGHT_LOOP), or the app silently shades fewer lights.
        log_text = (BUILDS_DIR / log_name).read_text(encoding="utf-8", errors="replace")
        shader_problems, kept_variants = unity_variants.shader_variant_problems(variant, log_text)
        if shader_problems:
            _write_summary(
                {
                    "status": "FAIL",
                    "stage": "unity_shader_light_loop",
                    "renderer_variant": variant,
                    "problems": shader_problems,
                    "log_path": str(BUILDS_DIR / log_name),
                }
            )
            return 5
        modified = changed_tracked_files(tracked_before, tracked_file_hashes())
        if modified:
            _write_summary(
                {
                    "status": "FAIL",
                    "stage": "unity_export_modified_tracked_files",
                    "modified_tracked_files": modified,
                    "reason": "the Unity export changed tracked files; the built app may not match the committed project. Review them (git diff), commit or revert, and rebuild.",
                }
            )
            return 4

    team_id = discover_team_id()
    device_udid = discover_available_device_udid()
    builds = []
    if default_variant:
        builds.append(
            _build_and_archive_unity_xcode(
                name="UnityBenchShell",
                bundle_id=UNITY_SHELL_BUNDLE_ID,
                xcode_dir=UNITY_SHELL_XCODE_OUT,
                derived_dir=BUILDS_DIR / "DerivedData-unity-shell",
                team_id=team_id,
                device_udid=device_udid,
                archive=not args.no_archive,
                renderer_variant=variant,
                allow_provisioning_updates=args.allow_provisioning_updates,
            )
        )
    bench = _build_and_archive_unity_xcode(
        name="UnityBench",
        bundle_id=unity_variants.bundle_id(variant),
        xcode_dir=bench_xcode,
        derived_dir=bench_derived,
        team_id=team_id,
        device_udid=device_udid,
        archive=not args.no_archive,
        renderer_variant=variant,
        allow_provisioning_updates=args.allow_provisioning_updates,
    )
    if not args.skip_unity_export:
        bench["light_loop"] = unity_variants.LIGHT_LOOPS[variant]
        bench["lit_shader_fragment_variants"] = sorted({" ".join(k) or "<none>" for k in kept_variants})
    builds.append(bench)

    frozen = {
        "baseline_id": "U0",
        "unity_version": selected["version"],
        "urp_version": "17.7.0",
        # The variant of this build; each app's own is `builds[].renderer_variant`.
        "renderer_variant": variant,
        "graphics_api": "Metal",
        "scripting_backend": "IL2CPP",
        "architecture": "ARM64",
        "configuration": "Release-NonDevelopment",
        "color_space": "Linear",
        "msaa": 4,
        "render_scale": 1.0,
        "hdr": False,
        "srp_batcher": True,
        "managed_stripping": "High",
        "strip_engine_code": True,
        "on_demand_rendering_idle_interval": 60,
    }
    if default_variant:
        (BUILDS_DIR / "unity-u0-frozen-config.json").write_text(json.dumps(frozen, indent=2) + "\n", encoding="utf-8")
    _write_summary(
        {
            "status": "PASS",
            "built_utc": datetime.now(timezone.utc).isoformat(),
            "editor": selected,
            "frozen_config": frozen,
            "renderer_variants": {
                v: unity_variants.bundle_id(v) for v in sorted({str(b.get("renderer_variant") or unity_variants.FORWARD) for b in merge_builds(previous, builds)})
            },
            "restored_variant_files": restored,
            "builds": merge_builds(previous, builds),
        }
    )
    return 0


def _load_summary() -> dict[str, Any] | None:
    try:
        data = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) and data.get("status") == "PASS" else None


if __name__ == "__main__":
    raise SystemExit(main())
